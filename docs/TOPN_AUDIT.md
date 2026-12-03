# Synapse TopN 审计记录

参考 EMCAD_20261117/261129_DySampledtscy_PointRendkndxh 的 train_synapse.py、trainer.py、utils/utils.py、utils/synapse_candidate_selection.py、sh/start_train_synapse.sh。未修改参考仓库。

- 每轮训练更新结束后，12例完整Dice-only评估；候选进入榜单后再次完整评估四指标。
- 门槛包含边界；榜单满后严格大于最小Dice；不使用HD95决定排名；同分保留早轮次。
- 历史评价空类约定与参考一致，仍有纯假阳性被计为Dice=1的风险；HD95/ASSD不传真实spacing，不能称毫米。
- 评估使用模型eval、no_grad、状态检查及恢复，未传optimizer。静态审查没有测试集反向传播或optimizer.step；参数版本检测不是对任意恶意原地写入的完整证明。
- 固定末轮额外保留，可配置关闭。候选文件使用1基epoch，末轮旧命名使用0基。
- 使用test_vol进行权重选择属于模型选择，不能将选中权重的同一test_vol表现当独立盲测。
- 本次实际测试：从提交9f9ea970ec7c735c14992f2bc4a565226fefa083读取两份纯Python规则文件，复制到本地容器并比对字符FNV-1a校验值（2950799911、1167761612），执行python -m unittest discover -s tests -v，3项通过（门槛及平分、400轮模拟、配置及命名）。
- GPU真实病例评估、真实模型参数不变性运行检查、完整训练、Conda安装、Shell运行：NOT RUN。容器只有CPU，GitHub域名在容器不可解析，远程源码通过GitHub接口修改。
