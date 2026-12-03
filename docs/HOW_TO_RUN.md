# 运行说明（未完成GPU验收）

- 安装：`bash sh/install_MISSFormer.sh`，后台执行；查看打印的install.log。
- 训练：`bash sh/start_train_synapse.sh`，默认按CONDA_ENV_PREFIX激活MISSFormer并后台启动。
- 指定GPU：`CUDA_VISIBLE_DEVICES=1 bash sh/start_train_synapse.sh`。
- 指定数据：`DATA_ROOT=/公共目录/data/Synapse bash sh/start_train_synapse.sh`。
- 测试：`CKPT=/实际实验目录/epoch_399.pth bash sh/start_test_synapse.sh`。
- 默认共享测试权重：上四级/pretrained_pth/MISSFormer/missformer_synapse.pth，需要真实存在。
- 训练产物：model_pth/Synapse/dataset_Synapse/model_MISSFormer/img_224/batch_24/epochs_400/lr_0.05/seed_1234/deterministic_1/YYYYMMDDHHMMSS。
- 无独立验证入口，保留作者18/12划分；新增test_vol在线TopN评估，不能将末轮权重称为best。
- 暂无ACDC、ColonDB入口，不提供虚假的启动命令。
- 使用 `bash -n sh/install_MISSFormer.sh`、`bash -n sh/start_train_synapse.sh`、`bash -n sh/start_test_synapse.sh` 检查语法。
- 使用 `python -m compileall -q train.py test.py trainer.py utils.py experiment_paths.py networks datasets` 检查Python语法。
- 以上命令是供服务器执行的验收步骤，并非已经通过的测试记录。

## TopN 在线观察（新增）

默认 SYNAPSE_TOPK_ENABLED=1、SYNAPSE_TOPK_SIZE=6、SYNAPSE_TOPK_DICE_THRESHOLD=0、SYNAPSE_SAVE_FINAL=1。每轮训练结束后完整12例只读 Dice 筛选；入榜候选另做一次完整推理得到 Dice/HD95/IoU/ASSD。排名用第一次 Dice，权重名用第二次 Dice百分数、HD95网格单位，候选epoch从1计数。末轮独立权重仍沿用原作者零基epoch_399.pth命名。关闭TopN仍每轮评估并保存best.pth；若只想保留榜单/最佳权重，可关闭SAVE_FINAL。历史CSV/JSONL保留已淘汰候选记录。参数版本及缓冲区检查、eval/no_grad、训练模式及随机状态恢复均在评估内执行；不使用测试标签反传或更新优化器，但用test_vol挑权重仍属于测试集模型选择，不能当独立盲测。

    CONDA_BASE=/home/mlf/anaconda3 CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/MISSFormer SYNAPSE_TOPK_SIZE=8 SYNAPSE_TOPK_DICE_THRESHOLD=80 bash sh/start_train_synapse.sh

安装、训练、测试都使用 CONDA_BASE 与 CONDA_ENV_PREFIX；安装按 prefix 创建环境，训练测试自动激活完整路径。默认环境 MISSFormer，不使用 transunet。尚未在真实GPU执行。

## 多种子连续训练及独立测试（仅Synapse）

沿用 EMCAD 的 source + wait 调度方式，新增默认训练完成后测试固定末轮权重的阶段。每个 seed 必须等待训练（含TopN）和独立测试进程均退出，才启动下一项。单次训练与测试仍默认nohup后台启动，立即返回终端；队列本身也默认后台运行。模型、训练参数、TopN及数据划分不变。

    bash sh/run_seed_queue.sh synapse 2222 3407 5678
    bash sh/run_seed_queue.sh synapse 2222 2222 3407 2222

默认 QUEUE_RUN_TEST=1、QUEUE_TEST_CHECKPOINT=final，测试当前seed的epoch_(MAX_EPOCHS-1).pth，不根据测试指标选择权重，不回退到共享权重。如果 SYNAPSE_SAVE_FINAL=0，需要显式设置 QUEUE_TEST_CHECKPOINT=ranked（TopN榜首或关闭TopN时的best.pth，存在测试集选择偏差），或 QUEUE_RUN_TEST=0（仅连续训练）。候选权重不存在时明确失败。测试入口支持 VOLUME_PATH 指定完整H5目录；队列传递与训练一致的目录。

    CUDA_VISIBLE_DEVICES=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
    QUEUE_RUN_TEST=0 bash sh/run_seed_queue.sh synapse 2222 3407
    SYNAPSE_SAVE_FINAL=0 QUEUE_TEST_CHECKPOINT=ranked bash sh/run_seed_queue.sh synapse 2222 3407

CONTINUE_ON_ERROR=0（默认）训练、测试或启动失败即停止；1则继续，最终退出状态仍为失败。RUN_PURPOSE 可填写实验目的。Conda路径、模型超参数及TopN参数仍由原训练脚本提供，测试继承实际配置。允许重复seed，保留输入顺序，每次重复运行均独立保存权重、日志和榜单；拒绝非法seed及其他数据集。CUDA_VISIBLE_DEVICES 必须是单个非负整数GPU编号，默认0。Linux flock（util-linux）保护同一项目目录下同一GPU的队列，第二条同GPU队列失败退出75；不同GPU可并行。同一项目之外的任务、单次手动启动器不受此队列锁限制。

队列日志目录 logs/seed_queue_synapse_gpu_GPU编号_YYYYMMDDHHMMSS/ 包含 queue.log、queue.pid、status、results.tsv。results.tsv 包含训练/测试目录、日志、选中权重、执行阶段及退出码。核对PID身份后 kill -TERM 队列PID，可向当前训练或测试转发TERM并停止后续种子。队列PID并不代表GPU仍在运行，需核查状态。训练和测试仍各自保存PID及独立日志。

验收：在本地以模拟nohup子进程运行 bash -n 与七组调度测试，验证三个种子严格 train-start/train-end/test-start/test-end 顺序、测试失败停止、启动失败继续、仅训练模式、同GPU队列互斥、测试时TERM停止、非法种子拒绝。模拟训练/测试未使用真实PyTorch、Conda、GPU或病例。正式运行前仍需服务器验收。ranked模式未单独运行验证。

训练、独立测试、队列目录均使用服务器本地时间精确到秒（YYYYMMDDHHMMSS），不再使用随机后缀。训练目录和训练日志共享同一个时间戳。重复seed串行运行时，各次训练开始时间不同；极端情况下同一秒创建完全相同的目录会直接报错而非覆盖已有结果。GPU编号仅用于区分不同GPU的队列。

## 实验启动参数与日志溯源

每次单独训练、测试以及队列内每个种子的训练/测试，都在原有时间戳目录中保存 launch_params.txt（Shell 启动参数、命令、PID、Conda、GPU、队列来源）、config.json（Python 最终解析参数）、run_metadata.json（Git commit/branch及已跟踪文件状态、Python/PyTorch/CUDA/cuDNN、依赖版本、GPU和驱动、实际数据划分信息）、data_split/（实际读取的清单快照及SHA256见metadata）。训练另有 training_details.json（真实SGD参数、损失权重、学习率调度、实际迭代数、数据增强、DataLoader和模型参数量）及 train_epoch_summary.csv（每轮按batch等权损失均值和训练耗时）。原有每轮Dice、TopN历史和TensorBoard均保留。测试记录 test_metrics.json（原有Dice/HD95逐病例及逐器官指标）、实际权重SHA256与 source_train_config.json（如权重旁有原训练配置）。测试CLI的学习率/训练轮数不代表生成该权重时实际使用的参数，应查看原训练配置。Git状态仅检查已跟踪文件，不保存源码补丁；清单哈希不等于完整数据集哈希。可选版本探测失败时记录不可用，不改变训练逻辑。未执行真实GPU验收。

## 文件加载审计

训练和独立测试目录新增 file_loads.log，记录 [FILE_LOAD] 事件（时间、角色、绝对路径、PID、状态及异常）。Shell后台运行日志也会收到这些事件；Conda初始化与激活成功记录在 launch_params.txt，启动前缺文件等错误追加到 logs/file_load_preflight.log。SUCCESS 表示实际读取/解析已完成，权重必须成功反序列化并应用 state_dict 才算成功；strict=False 的备用SegFormer入口保留原匹配规则并输出缺失/多余键。主MISSFormer训练不加载外部预训练权重，明确记录 SKIPPED，不改变原初始化。训练NPZ每个文件首次读出image/label后记录一次，共享标志在同一Dataset的多worker和多epoch之间去重；test_vol H5在每个训练进程首次读出时记录，后续评估不重复刷屏。重复读失败每次报告并原样抛异常。配置快照读取、权重指纹读取与实际权重应用分开记录，避免把文件存在或哈希成功误报为模型加载成功。队列的ranked模式记录榜单解析状态。新种子/新运行重新独立记录。未执行真实GPU和多worker数据验收。
