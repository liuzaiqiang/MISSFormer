# 运行说明（未完成GPU验收）

- 安装：`bash sh/install_MISSFormer.sh`，后台执行；查看打印的install.log。
- 训练：`bash sh/start_train_synapse.sh`，默认激活MISSFormer并后台启动。
- 指定GPU：`CUDA_VISIBLE_DEVICES=1 bash sh/start_train_synapse.sh`。
- 指定数据：`DATA_ROOT=/公共目录/data/Synapse bash sh/start_train_synapse.sh`。
- 测试：`CKPT=/实际实验目录/epoch_399.pth bash sh/start_test_synapse.sh`。
- 默认共享测试权重：上四级/pretrained_pth/MISSFormer/missformer_synapse.pth，需要真实存在。
- 训练产物：model_pth/Synapse/dataset_Synapse/model_MISSFormer/img_224/batch_24/epochs_400/lr_0.05/seed_1234/deterministic_1/时间随机目录。
- 无独立验证入口，保留作者18/12划分；不能将末轮权重称为best。
- 暂无ACDC、ColonDB入口，不提供虚假的启动命令。
- 使用 `bash -n sh/install_MISSFormer.sh`、`bash -n sh/start_train_synapse.sh`、`bash -n sh/start_test_synapse.sh` 检查语法。
- 使用 `python -m compileall -q train.py test.py trainer.py utils.py experiment_paths.py networks datasets` 检查Python语法。
- 以上命令是供服务器执行的验收步骤，并非已经通过的测试记录。
