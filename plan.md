## 2026-10-09：用户同意下一试为V10条件头修正版7轮

实现完成，尚未运行：实验 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_7ep_seed44`，独立 `pathvqa/train_v10_head_fixed_7ep.py` 默认epochs7/save5,6,7，启动脚本 `bash pathvqa/run_v10_head_fixed_7ep_seed44.sh`。共用训练/回调按真实预算保存并记录，原五轮入口默认不变。先绑定修正版五轮的20261009_102158_643548及原V1五轮seed44的20260926_2；新运行从零训练，无resume/权重加载。完成后CPU绘图→依次完整评估epoch5/6/7→各自对两既有基线配对10000/seed42（Overall/Yes-No/Free-form/what/where）；预定epoch7为主，5/6观察趋势，不择优。保留epoch_scores.json、最终报告/阶段状态/退出码/日志/ledger_fragment。独立产物 `pathvqa/outputs/v10_head_fixed/<7ep_experiment>_<timestamp>/`。

绘图兼容Windows/Linux和训练原目录trainer/trainer_state.json；横轴上限取实际max_steps，warmup从实际max_steps及报告ratio计算，分epoch及末轮窗口按真实训练轮数分组，无3075/93硬编码。最小CPU语法/Bash检查及既有五轮日志绘图兼容检查通过，未跑模型。仅授权这一试，GPU用户执行，失败即停，不重试/关机/Test/其他seed，结果回传后补两账本。

计划PathVQA model seed44/data seed42，从零训练7轮，沿用条件头修正版结构/初始化/分组基础LR/归一化/batch2累积16/clip1/3%warmup；线性衰减覆盖完整7轮，因此与原五轮轨迹不同。保存并完整Validation评估epoch5/6/7，预定epoch7主结果，其他轮仅轨迹诊断；与修正版五轮epoch5（58.6835）及V1五轮seed44 epoch5（59.3386）做图像簇配对。既有入口硬编码五轮及saved_epochs=[3,4,5]，需独立7轮入口及训练配置，不能只改名称。独立产物，不覆盖历史，复用训练诊断并按真实总步数/warmup绘图，禁止硬编码3075/93。尚未实现或运行，GPU用户执行；失败即停，无自动重试/Test/其他seed/关机。余下最后一试不自动安排；完成后补两账本，账本无独立commit/push。

## 2026-10-09：既有epoch3/4 Validation补评估已完成

用户回传同一条件头修正版seed44的epoch3/4/5 Overall57.1337/58.0284/58.6835、Free-form25.2712/26.2285/27.2176。已补两账本；本次补评估授权完成，覆盖下方待运行状态，固定epoch5主checkpoint不变。不自动延长训练、增大LR、增加seed或跑Test；剩余两次训练尝试仍待用户选择。后续若选择延长，应独立记录完整训练时长与scheduler/恢复方式，不能将重排衰减的从零训练与原epoch5简单视为同轨迹。

## 2026-10-09：条件头修正版已完成；剩余两试暂不指定

新增用户授权只评估既有epoch3、4：入口 `bash pathvqa/run_v10_head_fixed_epoch3_4_validation.sh`，精确绑定条件头修正版seed44的20261009_102158_643548产物，按3→4串行完整Validation，原生成评分协议不变；新目录epoch3_4_validation_<timestamp>，保存预测/summary/日志/退出码及epoch_scores.json。epoch5既有summary仅复用汇总，仍为原主结果，不以最高分重新挑主checkpoint。失败即停，不重训、不跑Test/其他seed/重试/关机，GPU用户执行；结果回传后补两账本。

曲线分析完成：SSH只读下载唯一已完成实验 `..._20261009_102158_643548` 的4份日志，本机纯CPU绘制loss+重建组LR、裁剪前/后梯度、LN/偏移尺度、有效融合地图/层权重/摘要RMS。产物 `pathvqa/outputs/cpu_curve_audit_20261009/`，完整口径与缺失项见report.md和两账本；不能用训练下降直接决定延长训练，不按梯度或地图熵单独判贡献。未跑模型/新实验/GPU状态命令、未修改服务器文件；剩余训练候选仍待用户决定。下方“尚未绘图”是历史状态，由本条覆盖。

用户回传PathVQA seed44固定epoch5 Validation Overall58.6835：对原V10 +0.9746pp、配对CI[+0.1117,+1.8222]；对V1 -0.6551pp、CI跨零，where探索性下降5.3790pp。两账本已更新。本条覆盖下方同名尚未运行状态，授权单次实验结束；不追加Test/seed/重试。接下来讨论训练曲线辅助分析，先读已有trainer/trainer_state.json和v10_diagnostics.jsonl；目前只有汇总报告，没有实际轨迹，尚未绘图或实施脚本。余下两试待用户选择，不擅自安排LR扫描或结构修改。

## 2026-10-09：已授权单次V10条件头修正版，代码准备、尚未运行

实验 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44`。仅组合三项：融合地图读取共同Value后的2560维摘要加可学习LayerNorm；Meta-Net两层权重/bias均为默认Linear初始化；Meta-Net LR3e-4、新LN LR1e-4。原V10模型及存档不改；薄子类在原V10初始化后，用同seed独立CPU随机流重建默认头，共有参数（含Meta-Net第一层）逐张量校验不变。新config/weights/backend独立，预计参数1,691,043（原1,685,923＋LN5,120），启动逐组实数核验。

沿用原五轮协议：44/42、batch2/accum16、3% warmup/linear、clip1、归一化False、保存3/4/5，固定epoch5完整Validation6259题/832图。独立入口 `bash pathvqa/run_v10_head_fixed_seed44.sh`；原V10 seed44依据完整report/config/协议及57.7089分数定位唯一产物，不按最新目录选择；可用 `--original-v10-run` 明确指定。另绑定原V1 seed44目录20260926_2（59.3386）。分别使用既有预测图像簇配对10000/seed42，输出Overall/Yes-No/Free-form/what/where；组合实验不能分别归因三项。

保留已有诊断并增加summary_pre_ln_rms/summary_post_ln_rms；首批梯度为裁剪前，Trainer grad_norm为裁剪前总梯度，on_pre_optimizer_step各组为裁剪后。复用原真实Train预检及保存重载/cache检查，不增加测试套件。仅本机语法/参数算术CPU检查，真实张量初值/梯度核验随用户启动的GPU预检执行，助手未启动。产物 `pathvqa/outputs/v10_head_fixed/<experiment>_<timestamp>/`；失败即停，不重试、不关机、不跑Test/其他seed/剩余候选。结果回传后更新两账本和计划，文档不单独提交。

## 2026-10-09：CoCoOp代码核对后的三次候选（仅讨论，未授权实施/运行）

已核对本地CoCoOp-style：post-merger原生视觉token均值→2560/160/2560 ReLU Meta-Net→共享偏移加到前置P20；无问题条件/Visual18/摘要LN，Meta-Net默认Linear初始化、LR3e-4。V10有Visual18，输出Normal(0,1e-4)/bias0、Meta-Net LR1e-4、固定5轮；CoCoOp历史PathVQA是3轮且累积归一化历史证据不足，不能仅归因地图。PathVQA同Validation三seedCoCoOp56.3136±1.1367，V10为56.7556±0.9428；不能混用CoCoOp Test56.9529或单seed57.4053宣称V10均分更低。

优先候选：1）V10仅在融合后的2560维摘要、Meta-Net之前加LayerNorm，其余固定；2）在候选1基础上采用CoCoOp的Meta-Net默认输出初始化与LR3e-4作为一个明确的优化配置组合，不能分别归因初始化/LR；3）在前两项选定的明确参考配置上加入均匀全局池化路径，地图为(1-lambda)/N+lambda*sum(beta_l*a_l)，lambda=sigmoid(s)，初值0.1，融合摘要后单次LN及同一Meta-Net，保留Visual18，除混合门外不新增第二Meta-Net。lambda=0对应带LN且保留Visual18的CoCoOp-style结构极限，不等于历史原CoCoOp完整协议。三项均为PathVQA seed44、固定5轮Validation讨论候选，无自动训练/关机/其他seed；最终执行定义须等用户选择，不视为已排入执行队列。

更换层位7/15/23（自然第8/16/24层）暂不优先：目前没有证明5/11/17错误，且只影响Key/地图，不改变共同Value仍来自最终merger。原CLIP CoCoOp输入是L2归一化后的全局视觉向量、用于类别相似度分类；本地为未归一化post-merger token均值和生成式CE，只有条件共享偏移的思路迁移。相关结论应保持版本与任务边界。

## 2026-10-09：PathVQA V10三seed队列已完成，自动关机失败

用户回传固定epoch5 Validation：44/45/46 Overall57.7089/55.8236/56.7343，均值56.7556±0.9428，对同seed V1平均-2.1036pp，三项Overall配对CI均低于零。下方“尚未运行”为历史准备状态，由本条覆盖；已补两账本，真实时间戳产物路径/训练元数据待补。授权队列已经结束，不增加seed、重试、调参或其他数据集。自动关机实际调用报Exec format error，未成功，须由用户确认服务器状态并处理；助手未执行GPU或远程关机。

## 2026-10-08 用户扩展授权：PathVQA V10三seed串行，结束后自动关机

实现状态：代码已准备，尚未运行。复用 `slake.train_v10` 的模型、优化器、五轮保存和预检，仅新增 PathVQA 数据/Train图像读取以及 model seed 参数；独立入口 `bash pathvqa/run_v10_seeds44_45_46_shutdown.sh`。严格44→45→46，每项完整 Validation 后保存同seed V1配对统计（10000/seed42），全成功才输出三seed mean±sample std(ddof=1)。产物 `pathvqa/outputs/v10/suite_<timestamp>/`，各seed独立子目录，保存 seed_results、final_report、suite_status、ledger_fragment 和逐阶段日志。失败退出码与后续未运行seed落盘后停止。

关机延迟明确为600秒：报告与状态落盘后启动脱离会话的纯CPU计时子进程，实际等待十分钟才调用 `/usr/bin/shutdown`，不向可能忽略延迟参数的AutoDL封装传 `+10`。普通Python队列入口默认不关机；只有上述专用脚本显式启用。关机安排/调用失败另存 shutdown_status.json 和 shutdown.log。助手没有启动GPU或实际关机，结果回传后补两账本。

本条覆盖下方原单seed44及不自动关机设置；V10结构、初始化、学习率和五轮训练协议不变。新增完整队列model seeds44/45/46，data seed均42，各自从零训练并固定epoch5完整PathVQA Validation，不跑Test、不择优、不重训基线。实验名分别为pathvqa_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44、seed45、seed46，按44→45→46严格串行，各自独立输出。

逐seed配对同seed原五轮V1：44绑定pathvqa/outputs/visual_selection_prefix/pathvqa_v1_norm_fixed_5ep_seed44_20260926_2，45绑定pathvqa/outputs/visual_selection_prefix/pathvqa_v1_norm_fixed_5ep_seed45_20260926，46绑定pathvqa/outputs/visual_selection_prefix/pathvqa_v1_norm_fixed_5ep_seed46_20260926，均读取eval_validation/epoch_5既有预测并核验身份，不按最新目录猜测。保存逐seed图像簇配对CI与Overall/Yes-No/Free-form/问题类型；成功后汇总三seed均值±样本标准差（ddof=1），不选最高seed作为主结果。

用户明确授权本次串行入口结束后自动关机。入口由用户亲自启动，助手只本机准备代码/CPU检查/相关提交推送，绝不直接执行任何GPU或关机操作。成功跑完全部训练、评估、配对和汇总后先落盘总报告/日志/退出码再调用已有AutoDL关机方式。失败仍按既定规则停止，不自动重试；记录失败seed、未运行队列和错误退出码后也关机，避免空闲计费；关机调用失败另行记录。检查stdout重定向/pipefail与退出处理，防止漏记失败或报告尚未写完就关机。结果回传后更新两账本和计划，不做仅账本提交。

## 2026-10-08 用户授权：PathVQA V10单seed五轮Validation

计划实验pathvqa_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44，尚未执行。完整复用已跑通的SLAKE V10结构、共有初始化及V1五轮训练协议，不调参、不改地图/层权重/Meta-Net，仅迁移到PathVQA。model seed44/data seed42，batch2/accum16，save3/4/5，固定epoch5完整Validation6259题/832图，不跑Test或其他seed。主对照为pathvqa/outputs/visual_selection_prefix/pathvqa_v1_norm_fixed_5ep_seed44_20260926_2/eval_validation/epoch_5（59.3386），做Overall/Yes-No/Free-form/what/where图像簇配对bootstrap10000次seed42；只读取既有基线预测。独立输出，不覆盖SLAKE或原V1；本机实现/CPU检查并提交推送，所有GPU检查、训练、评估由用户亲自启动，失败即停，无重试或自动关机。结果回传后更新两账本及计划，不做账本独立提交。既有CoCoOp可作三轮历史参考，须保留协议差异，不因本次自动安排其重训。

## 2026-10-08 用户授权：V10在SLAKE单seed试验，训练沿用五轮V1

> **2026-10-08 V10已完成，用户回传固定epoch5完整Test及配对结果：** seed44，1632/2094，Overall77.94，OPEN73.45/CLOSED84.69。对同seed五轮V1 +2.3878pp，图像簇95%配对CI[+0.8889,+3.8911]；对三轮CoCoOp +0.9074pp，CI[-0.3792,+2.2212]。完整记录已补EXPERIMENT_RESULTS.md和result.md；下方“未运行/仅计划”均为此前准备状态，由本条覆盖。简化头部在此配置下有效，不证明64维冗余或梯度阻塞，未确认超越CoCoOp；五轮/三轮及Visual18差异保留。实际train_report与激活/梯度轨迹仍待回传。此次单次授权已完成，不自动安排其他seed、数据集或新变体，无GPU操作由助手执行。

> **实现准备完成，真实训练/Test尚未运行：** 独立`slake/visual_selection_v10.py`、`visual_selection_v10_interface.py`、`slake/train_v10.py`；新config/weights文件名和backend`v10-weighted-map`，原V1不变。入口`bash slake/run_v10_weighted_map_metanet_seed44.sh`，先绑定两条精确基线及9834有效Train/2094 Test，用户启动后先CPU张量检查，再真实Train batch的梯度/单次视觉与LLM/labels/保存重载和cache预检，通过后从头五轮→固定epoch5全语言Test→相对CoCoOp与V1的10000/seed42图像簇配对。失败即停、不重试、不关机。独立输出`slake/outputs/v10/runs/`；预检查放`prechecks/`，不当作训练结果。
>
> 已验证：本机4项NumPy/AST数值和协议测试及Python编译；服务器GPU完全不可见、内存载入本机代码的2项CPU mock张量测试，逐组实数1,685,923，共有28个张量逐一等于同seed原V1，CPU RNG相同，输出std0.0000998816/bias0，混合图像grid概率守恒/层门控与地图梯度/独立save-load通过。只读baseline预核验通过，CPU产物`slake/outputs/v10/prechecks/slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44_20261008_173524_696069`；未加载真实骨干、未使用GPU或进行训练/正式推理。新头用CPU独立generator状态，不调用全局torch.manual_seed重置CUDA；旧LN/投影/输出头只在构造原V1保留初值时临时存在，最终模型/优化器/存档彻底删除。

状态：仅计划，尚未实现或执行。本条覆盖本轮先前提出的三轮训练、Meta-Net学习率3e-4及CoCoOp初始化建议；用户明确要求训练配置沿用V1。原V1和历史基线保持冻结，本次仅授权以下单次V10，不自动增加seed、重试、其他数据集或参数搜索。

- 实验名：slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44；SLAKE官方完整中英train，从零训练，model seed44/data seed42，保存epoch3/4/5，固定epoch5完整Test（2094题），不跑Validation、不择优。独立产物目录拟用slake/outputs/v10/，不得覆盖既有结果。
- 结构：保留V1的P20、索引17的S8+Av10 Visual18、128维真实问题编码、索引5/11/17的独立Q/K地图、每图grid_thw概率合并及共同最终merger Value。保留问题条件层门控beta=softmax(layer_gate(u))。融合地图a=sum_l beta_l * merged_map_l，直接读取z=sum_j a_j * V_j；不再softmax，不额外除以3。删除三套Value LayerNorm、2560->64投影、分块拼接及旧192->2560输出头；改为一套带bias的2560->160->ReLU->2560 Meta-Net，输出共享偏移加到20个P20位置。原生视觉与DeepStack路径及真实问题mask不变。
- 训练：沿用V1的batch2/累积16、max_length2048、workers2、bf16、AdamW/weight_decay0/clip1、3%warmup及跨完整五轮的线性衰减。P20 LR0.3，S8 3e-5，Av10 1e-4，问题编码/QK/层门控/新Meta-Net均1e-4。P20 embedding-row与Visual18 Normal(0,0.02)初始化沿用V1；Meta-Net第一层常规初始化，最终输出层Normal(0,1e-4)、零bias，保留小幅非零初值。显式model_accepts_loss_kwargs=False，Accelerate累积1，不额外手工除loss。
- 预计参数：1,685,923（P20 51,200，S8 8,192，Av10 10,240，问题编码345,088，地图448,896，层门控387，Meta-Net821,920）；实现后须逐组审计，不把预估当运行实测。独立method/config/checkpoint及推理加载接口，禁止残留旧头参数进入优化器或存档。
- 比较：主对照为既有CoCoOp seed44完整Test77.03，绑定slake/outputs/cocoop/slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_143843_694315/eval_test/epoch_3；历史参考为V1 seed44五轮Test75.55，绑定slake/outputs/visual_selection_prefix/slake_v1_norm_fixed_5ep_seed44_20260928/eval_test/epoch_5。保存预测、Overall及OPEN/CLOSED/KVQA/VQA/EN/ZH，官方图像img_name簇配对bootstrap10000次/seed42。披露V10五轮且有Visual18、CoCoOp三轮且无Visual18，不把胜负全部归因于地图。只使用既有基线预测，不安排基线重训。
- 执行边界：本机编辑/CPU检查/相关代码commit及push；服务器仅用户运行source /etc/network_turbo后git pull --ff-only同步。所有GPU预检、训练、推理与评估由用户亲自执行；助手不启动。准备一条独立启动命令，失败即停，无自动重试或关机。结果回传后同任务更新EXPERIMENT_RESULTS.md、result.md与本计划，文档不做单独提交。

> **2026-10-08 SLAKE CoCoOp完整Test评估已回传：** 2094题1613正确，分项及评估路径已补两账本。复用既有epoch3，无新训练；仅配对统计内容待补。冻结V1/不自动加seed；计时聚合输出token数疑含P20，效率表使用前先CPU审计。

> **2026-10-08 SLAKE CoCoOp seed44 Test成绩已回传：** 三轮77.03，同seed V1五轮75.55；结果已记账，不重训。分项/配对CI和最终评估路径待回传；45/46未排期。本轮不据Test调参或改变冻结V1。

## 2026-10-08 用户要求SLAKE CoCoOp沿用PathVQA正式Test的参数

> **用户授权继续推理，准备仅评估入口：** `--evaluate-run slake/outputs/cocoop/slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_125232_604532`严格核对完成训练的身份/协议/epoch3 checkpoint，只评估2094题完整Test并配对V1；绝不进入训练分支。有效训练计数复用既有split/空答案过滤（9834，排除qid1622），保存排除清单，不改变监督或已训权重。新评估和状态放独立目录，保留原失败日志，GPU仍由用户亲自执行，无关机。

> **运行状态更正：训练已完成，Test被启动器计数核验阻断。** 用户运行`..._20261008_125232_604532`完成924步/epoch3，全部checkpoint存在；9835原始条目包含空答案qid1622，原loader实际训练9834，启动器未复用过滤口径。已CPU只读确认，无GPU操作、不重训、不直接绕过断言。后续应仅修正有效样本审计并准备指定epoch3的评估续跑入口，由用户执行；本次诊断未实施修复。

> **CPU核验已通过：** 本地两项无torch导入的协议/配对统计测试及Python编译检查通过；SSH只执行标准库/纯评分的`--precheck-only`，真实历史报告、完整中英Train/Test图片存在性、V1身份及2094题归档预测/参考答案/评分一致性通过。CPU产物`slake/outputs/cocoop/slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_124627_689238`只有预检查记录，不是训练结果，不可当作已运行实验。GPU训练/推理仍等待用户执行。

> **实现状态：代码已准备，尚未运行。** 独立入口 `bash slake/run_cocoop_style_seed44.sh`，实验 `slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44`；启动先只读核验历史报告/配置/日志及明确绑定的V1，失败即停、不重试、不关机。2026-10-08 SSH只读确认历史报告873120参数、LR0.3/3e-4、44/42、epoch3，日志WD0/warmup0.03/linear；历史batch覆盖值、执行commit、库版本及归一化未记录，未知项不当作已验证一致。原始引入源码7b94673的batch2/累积16/max_length2048/workers2/AdamW/bf16是源码旁证，不等于历史实际运行证明。V1精确参照为`slake/outputs/visual_selection_prefix/slake_v1_norm_fixed_5ep_seed44_20260928/eval_test/epoch_5`，2094题、75.55、三轮对五轮预算差异必须保留。新运行归一化False、完整中英Train与epoch3 Test；结果及失败保存在独立目录与ledger_fragment，用户回传后立即追加两份Windows账本。助手未启动GPU操作。

只准备/补SLAKE原CoCoOp-style seed44/data42，三轮固定epoch3全语言官方Test；不是五轮方案，不自动加45/46。以PathVQA正式Test对应历史P20/H160训练定义为模板：冻结同Qwen3-VL骨干，P20 embedding-row初始化，原生post-merger视觉token均值，正常初始化2560->160->2560 ReLU Meta-Net，共享P20偏移、位于完整chat前，无Visual18/问题条件；873120参数。P20 LR0.3/MetaNet3e-4，batch2/累积16，max_length2048，AdamW betas0.9/0.999 eps1e-8 WD0，warmup3%/linear，clip1，bf16，workers2。核对历史train_report或实际日志覆盖值，不能只用当前默认值宣称完全一致。

新入口使用已验证的累积归一化修正，并记录Trainer/Accelerate版本与实值；PathVQA旧基线归一化历史若无法证实一致，明确为协议差异，不照搬已知bug或悄悄声称逐位复现。只改SLAKE数据/官方评估，保持原问句和中英样本；不跑Validation，不按Test择优或调参，不自动关机。由用户执行全部GPU操作，工作AI本地实现/CPU检查/提交推送/提供独立命令。精确参数/初始化/runtime审计、Test分项和配对现有V1 seed44（固定epoch5，75.55，轮数不同须披露）均输出；结果完成后记双账本。代码和产物本轮尚未创建。

> **2026-10-08 更正与论文范围：** 电气LoRA-r8为3轮/seed47，V1同为seed47；此前seed44及V1 seed待补状态被此条覆盖。论文用汇总移除退休方法与开发历史，后续正文/表格不再引用。主账本保留历史以追溯。未新增训练或调参。

> **2026-10-08 电气V1成绩已回传：** 675/954=70.75，完全沿用PathVQA配置。电气LoRA-r8补齐3轮/seed44。电气V1不再列为无成绩；精确seed/运行名称/输出路径/报告及配对统计仍待补。不新增训练或调参。

> **2026-10-01 五任务已全部完成：** suite_20261001_134036_879815；PathVQA V1三seed最终Test59.1209±0.7169，RSVQA静态84.4362/CoCoOp86.1455。两账本已记全结果；RSVQA V1对LoRA及新基线的配对统计已补齐。以上任务不再列待跑，不重训、不据Test追加调参。剩余为电气V1/主表基线协议审计及缺口、效率汇总等此前计划；本轮无新增GPU任务。

## 2026-10-01 用户确定五项串行收尾实验

顺序：PathVQA最终归一化五轮V1 seed44/45/46各现有epoch5 checkpoint完整Test（仅评估、禁止重训或择优），随后RSVQA-LR静态Visual18+P20、原CoCoOp-style各seed44/data42从头五轮并固定epoch5完整Test。RSVQA两项均microbatch4/累积8，有效batch32，匹配已运行RSVQA V1/LoRA的batch设置；LoRA三轮与本次五轮仍需单列说明。静态69632参数，P20@0.3、S8@3e-5、Av10@1e-4；CoCoOp873120参数，无Visual18/问题条件，P20@0.3、MetaNet@3e-4，沿用历史2560->160->2560共享偏移定义。两项显式修正累积归一化，其他已定初始化/优化/评分不变。RSVQA官方active过滤及count区间评分复用既有接口。

实现时先以metadata明确绑定三seed正确checkpoint，核对缺失/身份错误即停止，不用目录最新匹配猜测。五任务串行失败即停，不自动重试，不覆盖产物；默认不自动关机。完成产物只有在身份与协议完整匹配后才可跳过。仅用户亲自执行GPU操作；助手准备本地代码/CPU检查/提交推送/一键命令。收集PathVQA每seed及均值±样本SD、RSVQA各组OA/AA/题型及现有V1/LoRA配对图像簇CI；所有完成及失败任务即时记两账本，状态更新plan。本批不增加Validation评估、其他seed或调参。

> **2026-10-01 LoRA-r2配对统计已补齐：** V1−LoRA Overall+2.2368，95%图像簇配对CI[1.2824,3.2133]；两份账本已更新，不再列为待提取。不新增GPU实验。

> **2026-10-01 LoRA-r2 b1a32已完成：** seed44固定五轮Validation57.1018，V1同seed高2.2368；已更新两份账本。覆盖旧待运行状态，不重跑。配对文件仅提供服务器路径，尚缺内容；不启动额外训练/推理，后续可只读提取。

> **2026-09-30 三项消融已完成：** C-static56.7343、C-qmap58.7314、C-noVisual57.9805，均seed44五轮Validation，完整记录见两份账本。原队列不重跑、不自动补seed；uniform仍延期至审稿要求。LoRA-r2代码准备状态不等于已运行，本轮未启动任何GPU工作。

## 2026-09-30 LoRA-r2 OOM后重跑：batch1/累积32，待用户执行

状态更正：下方原batch2准备记录对应运行已被用户执行并在837/3075步OOM。原运行无epoch5结果。独立脚本仍为`pathvqa/run_lora_full_model_attention_r2_norm_fixed_5ep_seed44.sh`，现在启动新实验`pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44`，microbatch1/累积32、有效batch32；从头五轮，其余配置及固定epoch5 Validation、10000次seed42配对均不变。重跑尚未启动，所有GPU操作由用户执行；不加入消融队列，不自动关机或重试。保留原目录和历史记录。此条更新上方旧的LoRA-r2准备状态。

## 2026-09-30 PathVQA LoRA-r2近似等参数预算对照：原batch2准备记录（后续OOM）

独立实验`pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_seed44`，不插入或更改当前C-static→C-qmap→C-noVisual队列。复用现有LoRA全attention训练器，24层ViT qkv/proj及36层LLM q/k/v/o，共192目标；标准r2/alpha4/dropout0.05、rsLoRA关闭，无Prompt。预计并强制审计1,769,472参数，比V1 1,864,963少约5.12%，仅称近似等参数预算。model44/data42，从头5轮、batch2/累积16、LR1e-4、原AdamW/clip1/3% warmup线性衰减、`model_accepts_loss_kwargs=False`；保存epoch3/4/5，仅固定epoch5完整Validation，对原五轮V1 59.3386做图像簇10000次seed42配对总体及题型统计。记录版本、执行提交、参数量、训练耗时和峰值显存；历史r8三轮/未知历史归一化仅作带协议差异标注的参考。独立脚本`pathvqa/run_lora_full_model_attention_r2_norm_fixed_5ep_seed44.sh`，输出`pathvqa/outputs/lora/`；GPU全部由用户执行，无自动关机、Test、其他seed或搜索。当前只实现与本地CPU静态检查，结果回传后再追加两份账本。

## 2026-09-30 用户确定三项PathVQA消融

实现状态：已准备串行目标`pathvqa_v1_c_ablations_static_qmap_noVisual_5ep_seed44`，等待用户亲自运行。顺序C-static→C-qmap→C-noVisual，失败即停、强制不关机。未找到现有完全匹配结果；运行时仍按完整产物与训练协议核验复用。独立名称`pathvqa_v1_c_static_norm_fixed_5ep_seed44`、`pathvqa_v1_c_qmap_norm_fixed_5ep_seed44`、`pathvqa_v1_c_no_visual_norm_fixed_5ep_seed44`，产物位于`pathvqa/outputs/visual_selection_prefix/ablations/`。参数69,632/1,815,811/1,846,531；C-qmap三条128维向量初始化为原query Linear的bias（Uniform[-1/sqrt128,+1/sqrt128]，即原query在u=0的输出），不加温度或尺度修正，共有参数和全局RNG保持原V1。保存epoch3/4/5、固定epoch5 Validation，按图像簇10000次seed42配对原59.3386。预检核验目标路径切断、保留分支梯度、原生embedding及20-token注入、缓存和保存重载一致；日志保留梯度、训练时间和峰值显存。结果尚未产生，用户回传后立即追加两份本地账本，不将代码准备记为已完成实验。

本轮只准备C-static、C-qmap、C-noVisual，按此顺序串行，均model seed44/data seed42，归一化五轮、固定epoch5 Validation，从头训练，对照原V1 59.3386。C-static即静态Visual18+P20，同数据集同协议不重复命名跑两遍；不能以RSVQA结果替代PathVQA。C-qmap每层以独立、跨样本共享的可学习query向量替换原问题生成query，其余keys/maps/共同Value/问题层权重/映射/P20/Visual18保留；query尺度应按原实现初始化口径审计，不额外调温度。C-noVisual仅移除Visual18，保留原生5/11/17特征读取与完整动态分支。C-uniform延期至审稿要求；不补其他seed或Test。保留共有参数初值、数据顺序与原五轮优化协议，删除模块不扰动共有初始化；记录实际参数与单因素边界。提供串行失败即停入口，不自动重试，不继承旧任务自动关机设置；本轮未要求关机，默认关闭。所有GPU工作由用户亲自启动。此条覆盖上方旧建议优先级。

## 2026-09-30 剩余论文补实验清单（规划，不自动运行）

优先级更新：不再继续结构搜索，已有A/B及视觉布局负结果直接复用。以下覆盖旧矩阵的执行优先级，不删除历史。

1. 先完成CPU协议/产物审计：PathVQA/SLAKE/电气各基线的归一化、split、epoch与精确运行身份；已有兼容产物复用，只列出确实缺失的重训项。补V1B对原V1、RSVQA V1对LoRA的图像簇配对CI。
2. RSVQA补静态Visual18+P20和原CoCoOp-style（无Visual18），seed44，固定五轮、相同数据/评分/归一化；共2次训练。不据Test继续调参，不补RSVQA其他seed。
3. PathVQA最终固定epoch5 V1 checkpoints seeds44/45/46做Test，仅评估不重训；明确当前58.8592均值来自Validation。主表基线经第1项审核后补齐，不混旧3轮未知协议和新5轮结果作纯架构归因。
4. 核心消融统一PathVQA seed44、归一化五轮、固定epoch5 Validation，从头训练：C-static移除动态分支保留P20+Visual18；C-qmap以与问题无关的可学习query替换地图query，保留问题条件层门控；C-uniform三层地图固定均匀保留其余映射；C-noVisual移除Visual18保留动态分支。优先前两项，后两项补完整机制表；这不是推理时关模块。若已有同协议结果则复用。C-static/C-qmap追加45/46属于预定可选稳定性补证，不按掉分大小挑选。
5. 电气补冻结V1，先seed47与历史主seed对应；先核验有效样本/设备场景划分与基线协议，再决定补48/49。不得复用缺图自动计正确口径。SLAKE V1三seed已完成，不重训；其基线按审计决定缺口。
6. 效率表：先提取已有训练时长、峰值显存、参数量；不同时硬件/精度的延迟不横比，缺失且论文需要时由用户统一环境补测。
7. 可选单层17（保留192维条件容量）、最终五轮checkpoint机制干预和定性图；不排新层数/Prompt数/学习率/瓶颈宽度搜索，不新增数据集。A/B不补多seed作为默认任务。

> **2026-09-30 完成状态更新：** V1B seed44五轮Validation57.4533，RSVQA LoRA-r8 b4a8 seed44 Test87.0552，两项已记账，不重跑。保留原V1；未新增训练。LoRA本地配置三轮、V1五轮，比较须披露预算差异；现有预测可后续做配对图像簇CI，当前未回传。此条取代旧待运行状态。

> **2026-09-29 RSVQA-LR full-attention LoRA-r8已排期，V1B自动关机已取消。** 新LoRA仅做单独seed44实验：官方Train从头训练3 epochs，ViT 24层qkv/proj与LLM 36层q/k/v/o共192个目标，r8/alpha16/dropout0.05/LR1e-4，预计并强制核验7,077,888参数；microbatch2、累积16、有效batch32、3% warmup线性衰减、裁剪1，并显式`model_accepts_loss_kwargs=False`。固定epoch3完整Test，训练与推理为同一实验的两个阶段，不与V1B或其他实验串联。独立脚本无自动关机、无额外GPU冒烟；全部GPU操作由用户亲自启动。V1B普通目标继续保留；旧`_shutdown`别名仅兼容调用且强制不关机。

> **2026-09-29 V1B独立证据token消融已实现，等待用户亲自运行（关机安排已取消）。** 命名固定：已完成的879,364参数去瓶颈共享偏移为V1A；新V1B保留原V1全部1,864,963参数及初始化/学习率，把`b=prefix_output(ReLU(c))`从P20广播偏移改为序列`[P20;b;原chat]`。第21前缀位置attention有效、label=-100，不进入独立问题条件源；预检强制核对mRoPE、视觉mask、DeepStack、原生embedding不变、完整条件分支梯度、单次prefill注入与KV-cache/save-load一致。固定seed44/data42、五轮、epoch5 Validation，配对原V1，并在V1A产物存在时补B对A；两者同时改变映射与接口，不作单因素归因。GPU全由用户启动，不跑Test/其他seed/额外配置。

> **2026-09-29 两项结果已回传。** RSVQA-LR V1 b4a8 seed44固定epoch5 Test OA85.0360/AA86.0812，相对基座OA+27.4590；该运行完成不重复启动。PathVQA方案A去瓶颈保留偏移55.9035，对原五轮-3.4351且配对CI低于零，记为负消融，不自动调alpha或重训。方案B结果尚未回传；不得推断运行状态或补启动串行任务。继续收集已有约定的B与RSVQA静态/原CoCoOp结果；LoRA未新排期。

> **2026-09-29 用户确认补A与修改版B两项消融。** A恢复为待运行：已实现去瓶颈但保留共享偏移；B保留原V1全部瓶颈/层权重/输出头，仅将生成向量改为独立序列token。建议最小B为[P20;b;原chat]共20+1、静态P20不加b，保持原输出bias一次、1,864,963参数；20+3会另改变分层输出保留方式，不混为纯注入对照。B具体20+1为本轮建议，尚未实现。两项均PathVQA seed44/data42五轮固定epoch5，GPU全部由用户执行。直接摘要独立插入的旧B暂不排期；A/B失败不能以独立因素假设推断组合必败。保留小非零原输出头初始化时须诊断独立token尺度和梯度，初始化策略改变则另标协议变量，不事后据分数调尺度。

> **2026-09-29 用户纠正消融意图：独立证据token插入，不是摘要偏移。** 上方/下方已实现`pathvqa_v1_direct_summary_norm_fixed_5ep_seed44`仍为p_i+alpha*s，不能代表本次用户意图；该待运行方案暂缓，不自动启动或覆盖其代码/历史。用户想保留静态P20，将地图加权的2560维摘要以独立证据token（如20+3）注入。历史笔记B5提出过三个额外soft prompt但未找到完成实验记录；旧QDPT的CA生成Z10、GRASP全局原型token不等同于当前共同Value摘要直注；V1/V2/V3均为P20偏移。新候选保留三份摘要对应3个token，若先融合成一份则为20+1，二者需明确选定；不采用旧偏移幅度作为独立token的当然尺度标准。具体注入位置、归一化/尺度与层权重待方案明确，本轮仅纠正语义，不实现或启动新GPU实验。

> **2026-09-29 PathVQA五轮V1去瓶颈读写投影消融已实现，等待用户亲自运行。** 独立目标`pathvqa_v1_direct_summary_norm_fixed_5ep_seed44`保持三层地图、共同Value、各层LN、问题摘要/softmax层权重、P20、原Visual18和注入位置，只删除三套2560->64 `value_blocks`及192->2560 `prefix_output`/ReLU，改为`b=alpha*sum_l beta_l LN_l(z_l)`。仅新增FP32标量alpha@1e-4，总可训练879,364，较1,864,963减少985,599（52.8482%）；其余保留张量按原V1构造顺序逐张量核验。用户启动的首个真实Train batch先在eval/no_grad下计算旧V1输出和新摘要RMS，校准一次alpha0并恢复CPU/CUDA RNG，再以同一batch做训练态梯度预检；旧头只作为非参数临时校准张量并在校准后删除。model seed44/data seed42、batch2/累积16、归一化修正、五轮、保存3/4/5及固定epoch5 Validation均不变，配对原五轮V1 59.3386。所有GPU校准/训练/评估由用户执行，不跑Test/其他seed/额外配置，不自动关机。

> **2026-09-29 RSVQA-LR V1吞吐版已实现，等待用户运行。** 因用户实测32GB RTX5090仅约14,948MB显存、GPU峰值约47%，新增独立目标`rsvqa_v1_norm_fixed_5ep_b4a8_seed44`：microbatch2->4、累积16->8，有效batch仍32，epochs仍5，其余结构、初始化、学习率、调度、数据顺序与固定epoch5 Test均不变。真实batch预检同步扩大为4，先检查显存和梯度；该配置预期减少microbatch调度但并非逐位等价优化轨迹，结果须保留独立实验名。原batch2/累积16目标与产物不覆盖；GPU运行由用户执行，不自动关机。

> **2026-09-29 RSVQA-LR归一化五轮V1 seed44已实现，等待用户亲自运行。** 只做数据集迁移：原五轮V1结构、1,864,963参数、model seed44/data seed42、batch2/累积16、两档Visual18学习率、3% warmup线性衰减和`model_accepts_loss_kwargs=False`均不变。使用官方Train 57,223题从头训练，保存epoch3/4/5并固定epoch5完整Test；训练监督原始发布答案，Count评估再映射官方区间。训练与推理共享题型短答prompt，但条件分支只读原始真实问题。GPU预检/训练/Test只由用户启动，不自动关机，不补其他seed。

> **2026-09-29 RSVQA-LR规范化接口及基座Test已完成。** `rsvqa_lr_base_qwen3vl_test`在完整Test 10,004题/100图上得到OA57.5770、AA58.8947；四类为rural/urban69.0000、presence63.0457、count29.8948、comparison73.6382，图像簇95%CI[56.3944,58.7048]。这是不训练、不加载checkpoint的固定参照；`RSVQA/`的数据record契约和官方区间评分继续作为后续训练/评估唯一接口。结果已写两份账本，账本修改留本地随下一次相关代码提交，不单独提交。

> **2026-09-29 用户纠正并锁定CoCoOp基线：不加Visual18。** 已核对主账本2026-09-09 PathVQA CoCoOp-style P20/H160及slake/cocoop_prompt_tuning.py：仅P20与2560->160->2560 Meta-Net可训练，总873,120参数；原生post-merger视觉token均值生成共享P20偏移，无视觉Prompt、无问题条件。RSVQA沿用这个方法定义及原P20/Meta-Net学习率0.3/3e-4，不擅自加模块。下方助手建议CoCoOp+Visual18明确撤回，不实施。四组固定为原始Qwen3-VL、静态Visual18+P20、原CoCoOp-style（无Visual18）、完整V1；共同五轮与归一化/评分协议按既定计划。

> **2026-09-29 RSVQA-LR数据已由用户解压，拟定三训练四评估。** 用户回报服务器根`/root/autodl-tmp/dataset/RSVQA/6344334/`，Images_LR含772张256x256 RGB TIFF；split有效images/questions/answers分别Train572/57223/57223、Val100/10005/10005、Test100/10004/10004。只作用户回报，尚未全量复核。三个split文件均须先筛active=true再按ID关联并检查一致性；禁止把inactive其他split记录纳入训练，不用all_questions/all_answers重划分。实施前CPU全量校验图像ID跨split互斥、答案反向question_id、有效ID唯一、路径与评分计数类别。
> 用户拟比较原始Qwen3-VL零训练、Visual18+P20静态、CoCoOp-style与冻结V1，共三训练四次完整评估。建议seed44/data42，五轮固定epoch5；零训练不插入随机Prompt。为视觉适配条件一致，建议CoCoOp-style也保留同Visual18并明确命名为该变体，使用全局视觉池化条件P20，不声称严格复现原CoCoOp或单变量隔离全部V1机制。该CoCoOp细节仍为本轮建议，待实施确认。不预排RSVQA LoRA；遥感部分定位为冻结骨干Prompt家族迁移验证，不声称此数据集上优于LoRA，也不依据最终Test是否好看来决定补对手。统一归一化/评分/输入协议，报告Overall、题型准确率和AA；所有GPU操作由用户执行，本次只更新计划。
> **2026-09-28 用户安排明天补RSVQA-LR单seed跨域实验（计划日期2026-09-29）。** 默认model seed44/data seed42，沿用冻结归一化五轮V1及原Visual18两档学习率，固定epoch5；仅适配数据与官方评分，不扩展多seed/结构/LR搜索。实施前核验实际下载版本、图像级train/val/test划分、问题/答案处理和计数等评分口径，不凭清单推定数据已就绪。今天不启动；明天先准备与检查入口，再交付用户亲自运行全部GPU预检/训练/评估的命令。此为实验排期，不创建自动运行或提醒；本次不修改结果账本。

> **2026-09-28 SLAKE V1三seed结果已回传，覆盖等待运行状态。** 按当前全语言Test固定epoch5计划，44/45/46为75.55/76.31/78.37，均值76.7433±1.4591；精确运行身份/路径/样本数待补。三seed不重复训练；保留冻结V1，不据Test重开调参。性能均值接近历史旧QDPT但观测seed波动增大，论文不可声称跨域稳定性普遍改善。继续既定电气、基线协议审计和核心消融补证据规划，未启动任何新GPU操作。

> **2026-09-28 当前已实现，等待用户亲自运行：SLAKE固定V1三seed Test。** 完整冻结归一化修正五轮V1（P20、索引17 S8@3e-5+Av10@1e-4、5/11/17条件选择、共同Value与共享P20偏移，1,864,963参数），只将训练数据换为SLAKE官方train、评估换为全语言官方Test；model seeds44/45/46、data seed42严格串行，保存epoch3/4/5并固定epoch5，不跑Validation、不按Test挑checkpoint。新增目标`slake_v1_norm_fixed_5ep_seeds44_45_46_test`，任一seed失败即停止后续seed；GPU预检、训练与评估仅由用户启动，不自动关机。

> **2026-09-28 新阶段：冻结结构，规划论文补实验。** 用户要求列出SLAKE、自建电气与消融清单；此前停止的是新结构涨分探索，本次只规划最终V1的跨数据集验证与证据补全。以下为建议矩阵，不恢复深层Prompt/数量/LR扫描；其中SLAKE固定V1三seed现已获授权并进入上方待运行状态。

## 2026-09-28 论文补实验建议矩阵

### P0：冻结与协议审计（先CPU）
- 固定原归一化V1：P20+索引17 S8@3e-5/Av10@1e-4，5/11/17问题条件视觉选择、共同Value、共享条件偏移；1,864,963参数，五轮固定epoch5。保留所有负结果。
- 补齐PathVQA seed45/46精确输出身份；审计各旧基线实际归一化、初始化、训练预算、mask、分辨率、评分与版本。不可把旧3ep未知归一化直接当新5ep公平对照；通过审计且协议一致的产物复用，其余标历史或重跑匹配版。
- 新V1入口目前为PathVQA专用；SLAKE/电气旧入口不是新版迁移已完成的证据。迁移仅适配数据/评估，不改结构；分别验证问句mask、多图grid映射、语言/选项保留与答案排除、prefill缓存。
- SLAKE保持既定语言/OPEN-CLOSED/KVQA-VQA覆盖，Train/Validation/Test不混用。电气冻结有效样本ID与切分，旧972含18条缺图自动计正确，历史纠正为954；若新版数据变化需版本化不能硬套旧分母。按设备/场景/同源多视图检查泄漏与统计聚类单位。

### P1：跨数据集主结果
- SLAKE：固定V1，seeds44/45/46，data seed42，五轮固定epoch5；超参由PathVQA迁移，不在Test调参。报告Overall/OPEN/CLOSED/VQA/KVQA/EN/ZH。
- 电气：固定V1，建议主seed47与历史一致，复现seeds48/49在运行前固定；三seed方法间一致，data seed42。报告Overall及已有有效任务分组，按实际设备/场景/图像相关单元聚类。
- 三数据集主比较：Static P20、CoCoOp-style（标注近似复现）、冻结V1、Full-Attention LoRA-r8。冻结骨干零训练结果可作为背景。旧QDPT作为版本演进参考，协议不匹配不得声称单变量改进；旧SLAKE LoRA明显更强的结果必须保留。
- 主方法与关键基线采用匹配三seed及预先声明训练预算；各方法专属优化配置透明，非强制相同LR。统一训练/评估协议以外的历史结果单列。PathVQA新版主模型三seed训练已完成；锁定比较配置后再做最终Test，不能拿Validation58.8592当Test结果。SLAKE/电气也是配置锁定后最终评估，不按Test挑配置。
- 同设备/软件/精度/输入预算记录参数、训练时间、峰值显存、TTFT/TPOT；复用已有匹配测量，不另扩展性能测试矩阵。

### P2：PathVQA重训练消融（不是推理时关分支）
- A1 去动态分支：仅P20+原Visual18，原位置与各自LR不变；直接匹配静态底座，已有P20-only不能替代。
- A2 去问题引导地图：问题生成的三层query换成图像无关/问题无关可学习query，视觉keys/values及问题条件层门控保持原样；仅检验地图查询的问题依赖。
- A3 固定均匀地图：每张图有效token归一化均匀权重，保留原共同Value/三分块/问题层门控/输出路径，从头训练；检验非均匀选择，不能用已训练checkpoint uniform_map干预代替。
- A4 单层17视觉选择：只用层17生成地图，保留最终条件192维与输出容量，避免同时缩小瓶颈；报告真实参数变化，检验多层来源的必要性，不宣称严格等参数。实现细节另行审计。
- A5 去Visual18：移除视觉Prompt插入，其他动态选择/P20保持不变并从头训练；检验当前视觉适配作用，不用旧纯视觉Prompt或深层替换结果代替。
- 五项先在预先固定seed44以同五轮协议完成完整表，全部结果保留；论文核心多seed消融优先预定A1+A2补45/46，不以哪个掉分最大决定补seed。A3-A5若只跑单seed须显式标注。
- 不在三数据集复制全部消融；跨域机制如需要，仅在电气预先固定A1+A2作为补充，待预算决定。

### P3：复用与可选
- 已有三轮V1问题错配/均匀地图干预作为对应checkpoint依赖性证据；若图表声称最终五轮模型机制，应在冻结五轮checkpoint重放少量既定干预，不新增搜索。
- 复用学习率低LR、Visual20、Deep5、Deep10+10、位置V3、混合V2、3->5epoch已有结果，注明协议/单seed/联合变量。不得将旧QDPT或V0消融直接挂到新版V1。
- 可选层门控固定均匀、无问题卷积、无P20仅在论文明示其为核心创新时补；不排新Prompt数/宽度/层位/LR扫描或压缩训练。
- 所有新GPU预检/训练/评估均由用户亲自启动。此矩阵只是规划，不自动执行、提交或推送。

> **2026-09-28 最后一次探索已完成，探索正式结束。** 深层每层10+10 seed44固定epoch5为57.2935/89.4720/25.2074；对原五轮V1 Overall-2.0451，配对CI[-2.8918,-1.2314]，对Deep5也下降0.9107。保留原归一化五轮V1与已有三seed结果。遵守用户“无论如何最后一次”的决定，所有尚未执行的探索候选均不再排期，不补seed、不重试、不调参、不跑Test或压缩；后续仅整理已有结果。下方待运行及候选计划均为历史。

> **2026-09-27 最后一次探索实验已实现，等待用户亲自运行。** 独立目标`pathvqa_v1_deep_visual20_split_lr_l16_23_norm_fixed_5ep_seed44`：彻底移除Visual18，在ViT索引16～23各放独立低LR P10和高LR P10，分别为真实优化器组3e-5/1e-4，按低10后高10当层插入并立即移除。入口强制24 blocks、160个视觉Prompt、两组各81,920参数和总参数2,010,371；私有CPU随机流不改变V1共有初值，索引17条件特征在剥离临时Prompt后读取。保存epoch3/4/5、固定epoch5，并分别对原五轮V1 59.3386及Deep5 58.2042做10000次seed42图像簇配对比较。GPU由用户执行，命令显式启用脚本退出后自动关机；成功或失败均结束探索，不重试、不调参、不补seed、不跑Test或启动其他实验。

> **2026-09-27 用户明确指定最后一次实验：深层每层10+10，结束后无论结果不再追加探索。** 索引16-23共8层，每层独立10行LR3e-5+10行LR1e-4，当层插入移除，完全替换原Visual18；Normal(0,0.02)，独立初始化流不改变共有参数初值。共160个视觉Prompt、预计总可训练2,010,371。归一化V1 model seed44/data seed42，从头五轮，保持其他结构/训练/评估协议，固定epoch5 Validation。主对照原V1五轮seed44 59.3386，次对照逐层5 58.2042；图像簇配对10000次seed42。只交付干活AI实施指令，所有GPU预检/训练/评估由用户亲自启动。完成或失败均停止，不自动重试、调参、补seed、跑Test或开始后续实验；结果回传仅记录与总结。

> **2026-09-27 原Visual18统一低LR已完成，负结果。** 57.9805/88.5760/27.4729，对原五轮seed44 Overall-1.3580、Yes-No-2.3040，配对CI均低于零；保留原两档LR五轮V1。仅降低Av10 LR的同布局对照支持原配置，但不能判定机制或排除其他统一LR。三项视觉替代/消融均未改善；深层每层10+10仍为讨论候选，未启动，本次不自动增加运行。下方待运行状态为历史；今晚截止及用户执行全部GPU操作的边界不变。

> **2026-09-27 原版Visual18统一低学习率消融已实现，等待用户亲自运行。** 以归一化修正五轮V1 seed44为基准，保留索引17原始S8+Av10两张参数表、8后接10的排列、Normal(0,0.02)初始化及当层插入/移除前向；唯一训练改动是将Av10 LR从1e-4降至3e-5，使S8/Av10均为3e-5。总参数继续强制核验1,864,963，共有初值仍由既有V0/V1逐张量审计保证。独立目标`pathvqa_v1_visual18_uniform_lr3e5_norm_fixed_5ep_seed44`，保存epoch3/4/5并固定epoch5完整Validation，对原五轮V1 seed44 59.3386/90.8800/27.8877做10000次seed42图像簇配对比较。本次只检验原18布局中的两档LR与统一低LR，不概括其他LR设置；不跑深层10+10、Test、其他seed或额外配置。全部GPU操作由用户执行。

> **2026-09-27 用户纠正：撤销下方单层10+10解读。** 用户实际希望ViT深层索引16-23每层独立10个低LR3e-5 +10个高LR1e-4，当层插入移除，替换整个旧Visual18；不是单层20。另提出必须考虑统一低LR对照。建议先在原18布局仅将Av10的LR1e-4降为3e-5，所有初值/其余协议不变，直接检验原两档LR是否必要；该对照尚待用户确定执行顺序。若要证明深层10+10中的两档LR价值，还需同深层20布局统一低LR的匹配对照，不能用原18统一低LR代替。此轮仅修正计划与讨论，不实现或启动新实验；所有GPU操作仍由用户执行。

> **2026-09-27 新增消融方向：单层Visual20双学习率10+10。** 按用户“不同学习率10+10”理解为ViT索引17单层20个，前10行LR3e-5、后10行LR1e-4，不是深层每层20个。复用失败的统一Visual20的全部20行初值及共有参数初值，从头五轮seed44/data seed42，除视觉LR分配外保持其协议不变；预计1,867,011参数。双主参照为统一Visual20 57.7249（检验LR分配）与原8+10 V1 59.3386（替代方案性能）。5+5仅讨论备选、不排期；此前统一18建议暂不执行。本次交付干活AI实施要求，尚未修改代码或启动运行；所有GPU操作由用户本人执行。

> **2026-09-27 实验2已完成，负结果，覆盖下方待运行状态。** 深层16-23逐层5为58.2042/89.5680/26.9304；对原五轮seed44 Overall-1.1344、Yes-No-1.3120，配对区间均低于零。保留原五轮V1，不自动启动叠加或补seed。第三次预算尚未指定；若用于机制拆分，可考虑原18仅统一LR1e-4，但不是已授权运行。今晚截止、不做第三天；全部GPU操作由用户亲自执行。

> **2026-09-27 实验2已实现，等待用户亲自运行。** 以归一化修正五轮V1为基准，完整移除索引17的S8+Av10，改为ViT代码索引16～23共8层各自独立的P5；每层只在本block输入前按图像/帧分段插入，输出后立即移除，不跨层传递。入口强制骨干恰为24个block，否则训练前停止；索引17的条件特征钩子重挂在剥离Prompt后的真实视觉输出。40,960个深层视觉Prompt使用独立CPU随机流Normal(0,0.02)，不推进共有参数初始化随机流，统一LR1e-4；预计并强制核验总参数1,887,491。独立目标`pathvqa_v1_deep_visual5_l16_23_norm_fixed_5ep_seed44`，保存epoch3/4/5并固定epoch5 Validation，对五轮V1 seed44 59.3386做图像簇配对比较。只评价整套视觉适配布局，不单独归因于深度、数量或LR；不跑Test/其他seed。全部GPU预检、训练与评估由用户执行。

> **2026-09-27 实验1已完成，负结果。** 统一Visual20五轮seed44为57.7249/90.5920/24.9521；相对五轮V1 Overall-1.6137，配对CI[-2.4277,-0.8014]。原V1保持主候选。数量与前8行LR同时改变，不能认定18->20单独致损。建议将18个统一1e-4列为优先拆变量候选，深层逐层5仍待决策，叠加不自动进行；未授权新具体运行。今晚截止及用户亲自执行全部GPU操作的约束不变。下文等待重试为历史状态。

> **2026-09-27 Visual20首次启动失败，已修复，等待用户重试。** 失败发生在模型构造参数审计：子类删除`visual_s8/visual_av10`后仍先调用父类分组函数，父类访问旧字段触发`AttributeError`；未进入真实batch预检、训练或评估。修复仅改为Visual20子类直接返回六个实际参数组，不改变结构、初值、LR、五轮预算或评估协议。失败已记入两份账本；GPU重试仍只能由用户执行。

> **2026-09-27 截止与压缩方向更新（覆盖此前三天预算）。** 用户决定今晚结束探索，不做第三天；五轮V1保持主候选。今晚优先讨论/获取参数冗余证据：先查大矩阵权重谱，再用真实输入激活与压缩敏感性筛选，避免凭参数量或权重范数直接删层。当前仅确定诊断方向，具体压缩秩与训练尚未排定；后处理压缩后的存储参数量不得冒充从头训练的可训练参数量。所有涉及GPU的诊断、前向、评估与训练仍由用户亲自执行。

> **2026-09-27 五轮V1第三seed结果已回传。** 按当前seed46计划为58.7314/90.3360/27.2176；三seed Overall58.8592 +/-0.4299、range0.8309，参数1,864,963。seed45/46完整身份/输出路径及配对拟合明细待补，不重复训练。五轮三seed可作为当前主候选，1M压缩尚未排期，不自动增加训练/Test；所有GPU操作用户亲自执行。

> **2026-09-27 当前实验1已实现，等待用户亲自运行：五轮V1统一Visual20。** 以归一化修正、五轮seed44 V1为基准，仅把ViT代码索引17当层插入/移除的分组`S8@3e-5+Av10@1e-4`替换为单组静态Visual20@1e-4；初始化均为Normal(0,0.02)。前18行严格复用同seed原S8后接Av10的初值，新增2行使用独立CPU生成器且不推进全局CPU/CUDA RNG，从而保持P20、问题条件分支及输出头等共有参数初值一致。预计并强制核验1,867,011可训练参数。独立目标`pathvqa_v1_visual20_lr1e4_norm_fixed_5ep_seed44`，保存epoch3/4/5、固定epoch5完整Validation，并对五轮V1 seed44 59.3386做10000次seed42图像簇配对比较。本实验联合改变视觉Prompt数量18->20和学习率分组，只评价整套简化方案；不跑Test、其他seed或额外配置。全部GPU预检、训练和评估由用户执行。

> **2026-09-26 当前已授权并已实现：五轮V1 seed46复现，由用户亲自运行。** 在五轮seed45入口上仅将model seed改为46；data seed42、结构和1,864,963参数、初始化规则、各组LR、batch2/累积16、AdamW、裁剪1、`model_accepts_loss_kwargs=False`、5 epochs、3% warmup+线性衰减、保存epoch3/4/5及固定epoch5完整Validation全部不变。独立目标`pathvqa_v1_norm_fixed_5ep_seed46`；与旧三轮seed46做10000次seed42图像簇配对比较，并复用同一固定256+256清单分别审计三轮/五轮seed46。不跑Test、不补其他seed、不自动调参；所有GPU操作由用户执行。

> **2026-09-26 五轮seed45成绩节选已回传。** 按当前实验上下文为58.5077 Overall、90.4320 Yes/No、26.6752 Free-form；完整身份/精确输出路径及配对统计待补。五轮44/45均值58.9232、分差0.8309。下一候选原样五轮seed46，尚未授权；GPU操作均由用户执行。

> **2026-09-26 当前已授权并已实现：五轮V1 seed45复现，由用户亲自运行。** 唯一训练变量为model seed44->45；data seed42、V1结构、1,864,963参数、各组LR、batch2/累积16、AdamW、裁剪1、`model_accepts_loss_kwargs=False`、5 epochs、3% warmup+线性衰减到新终点、保存epoch3/4/5及固定epoch5完整Validation均与五轮seed44一致。独立实验`pathvqa_v1_norm_fixed_5ep_seed45`；与旧三轮seed45做10000次seed42图像簇配对比较，并用同一固定256+256清单分别审计三轮/五轮seed45的生成准确率和答案正文CE。不跑Test、不补其他seed、不自动调参。所有GPU操作由用户执行，助手只提供命令。

> **2026-09-26 五轮V1 seed44已完成。** 固定epoch5 Overall59.3386，对三轮+0.7669，CI[0,1.5370]；where+5.6235、what+0.0785。保存五轮单seed候选与三轮三seed参照，不混算。拟合探针输出manifest因新增来源元数据而文件SHA变化，但比较器已逐项核对两侧各256题的question ID、问题、答案、图像ID和分层，样本内容一致。下一训练为上方已授权的原样5ep seed45。所有涉及GPU的操作只能由用户本人执行。

> **2026-09-26 当前授权：归一化修正 V1 seed44 5-epoch 训练对照。** 从头训练，唯一实验变量是总预算3→5 epochs，3% warmup+线性衰减到新终点；保持修正V1架构、初始化、各组LR、batch2/累积16、AdamW、裁剪1、监督/生成及`model_accepts_loss_kwargs=False`。独立实验`pathvqa_v1_norm_fixed_5ep_seed44`，保存epoch3/4/5，固定epoch5为主结果；对原3-epoch V1做10000次seed42图像簇配对比较，并显式复用SHA256为`5ba0ae68...dfda930`的旧256+256样本清单比较生成准确率与答案正文CE。本地实现、检查、提交推送后已授权服务器运行；完成后停止，不加seed/Test/自动调参。

> **2026-09-26 V1 seed44 小规模拟合检查已完成。** Train/Validation各分层256题（不是官方Overall）为61.7188/53.1250；what仅25.0000/20.8333，where75.0000/64.5833，Yes/No96.8750/87.5000。开放回答在Train也明显欠拟合，罕见答案训练题尤差；同时epoch平均loss 0.8822→0.7100→0.6490，末20%均0.6389，未见反弹。唯一优先候选是保持V1结构/监督不变，做一次更长训练的单seed受控实验（建议5 epochs）；尚未授权，不自动启动。详细记录见两份账本，下文待执行状态为历史。

> **2026-09-26 V3已完成，保留V1。** 后置P20 seed44 Overall58.2361，对V1 -0.3355（CI[-1.0751,0.3930]），Free-form -1.0530；无收益，不自动补seed或扫描位置。精确输出路径、终点训练诊断待补；下一实验尚未排定。下文V3待运行为历史。

> **2026-09-25 当前授权：V3 后置条件 P20 单次 seed44。** 以归一化修正版 V1（非 V2）为唯一基准，保持全部 1,864,963 个参数和训练/评估协议，只将原有 20 个条件 Prompt 从完整 chat 前移动到完整图像段结束标记之后、真实问题之前。复用项目 `Qwen3ProcessorWithMMRL` 继承链，V3 processor 在原生图像展开和分词后预留占位与 `prompt_mask`，模型只做 embedding 替换和条件注入；不得在模型里再次插 token。先审计真实边界及 Qwen3-VL 的 mRoPE/DeepStack/KV-cache，完成本地实现、静态检查、提交推送；服务器由用户运行独立目标 `pathvqa_v3_postvisual_prefix_p20_norm_fixed_seed44`，真实 batch 预检通过才训练 3 epochs 并固定 epoch3 完整 PathVQA Validation。对归一化 V1 seed44 58.5717 做图像簇配对比较；不跑 Test、其他 seed、位置扫描或自动关机。成功或失败后将精确结果追加两份账本，本次只交付用户运行命令，不代启动。

> **2026-09-25 V2 alpha只读审计完成。** alpha有更新但接近全1，变化RMS0.01365、有效映射位置差异R约0.944%；没有样本级激活记录。V1继续作为参照，V2暂缓，无新增训练或推理排期。

> **2026-09-25 当前只读审计：V2 seed44 alpha 位置差异。** 已准备离线入口，仅加载既有epoch3 checkpoint和每20步训练JSONL，输出完整alpha、相对全1变化、共同层缩放与跨位置分解、按输出头W加权的有效映射R及早中晚裁剪后梯度。若未保存样本级c/b_l/逐位置偏移，明确记为缺失，不补模型前向。用户自行在服务器运行；收到机器可读结果后更新两份账本和设计笔记的候选结论，V1继续为参照，V2暂不继续、不排新训练。
> **2026-09-25 V2已完成，暂不继续。** 逐位置alpha[20,3]单seed44为58.0764 Overall，对修正V1 -0.4953（配对CI[-1.2189,0.2228]），Free-form -1.0849。未见收益，继续冻结V1为参照；不自动补seed/调alpha/增加输出头。可读已有alpha及有效偏移日志，但不是新训练前置要求；当前无新增训练排期。下文V2授权待运行状态为历史。
> **2026-09-25 当前授权实验：V2 P20逐位置三层混合系数，单次 seed44。** 以归一化修正版V1为基准，仅新增FP32自由alpha[20,3]全1初值，对现有输出头按64维输入块取三层分量，bias只加一次；预计总参数1,865,023。保持model seed44/data seed42、其余初始化/LR/Trainer归一化/3 epochs/固定epoch3 PathVQA Validation不变。先本地数值/接口预检并提交推送，服务器快进同步后仅运行本次目标；若预检不通过则停止，不解释为结构分数。主对照修正V1 seed44 58.5717，图像簇配对bootstrap10000次seed42；不跑Test、不补seed、不自动调整。完成或失败均立即记两份账本。
> **2026-09-25 最新完成：修正V1三seed齐全。** seed46 Validation57.58/90.1760/25.08（Overall/Yes-No/Free-form），where64.5477；三seed Overall约57.77 +/-0.72、range1.40，精确summary待补。原样复现阶段完成，下文seed46待运行状态为历史，不重复启动。当前冻结V1为参照；设计笔记新增“每个P20分别混合三层输出分量，+60参数”及备选，仅待讨论、未排期或授权，不启动训练/Test。
> **2026-09-25 当前实验：已准备修正 V1 的单次 model seed46 复现，须由用户在服务器亲自启动。** 唯一训练变量为初始化 seed45→46；data seed42、结构、1,864,963参数、归一化、训练与固定epoch3 Validation协议均沿用seed44/45。独立目标 `pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed46`，不跑Test、不补其他seed、不自动关机。结果出来后记录精确分数并与seed44/45共同报告，不能用三seed直接断言稳定性已解决。
> **2026-09-25 最新完成：修正V1 seed45。** 固定epoch3 Validation57.17 Overall、88.9920 Yes/No、25.43 Free-form、where63.5697；两seed均值约57.87、分差约1.40。下文seed45待运行状态为历史，不重复启动。待补精确summary、seed45配对统计及较大推理速度差异的环境/配置核查。建议下一训练候选原样seed46，尚未获本次运行授权；不改结构、不自动跑Test。账本留本地随下一相关代码提交。
> **2026-09-25 当前实验：已授权归一化修正版 V1 的单次 model seed45 复现。** 唯一训练变量为模型初始化 seed44→45；data seed42、架构、参数量、学习率组、优化器、batch2/累积16与已验证归一化、3 epochs、固定 epoch3 PathVQA Validation 及生成评分协议不变。从头训练，独立输出 `pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed45_*`；不跑 Test、不补其他 seed，不自动关机。与 seed44 的58.5717做同协议比较，完成后按实测更新两份账本；单个新 seed 不足以充分估计稳定性。
> **2026-09-25 最新状态：V1归一化修正版诊断及已有产物补读全部完成。** 正常58.5717；对原V1/修复V0/CoCoOp/Static的Overall配对CI均排除0。同类型问题错配-2.8759、跨类型-6.6784、均匀地图-1.2143，各自配对CI均为负；四个探索性子组、128题地图/摘要/偏移统计、同图换问题及同问题换条件图像的共同99题比较、60张既有分歧图均已读并记入两份账本。无需重复全量推理。现保留问题条件P20与非均匀地图；11/17虽最相近但不足以指定删层。下文待运行/重试状态为历史，不新增训练/Test/seed，不据单seed断言稳定性。账本修改留本地，按AGENTS.md随下一次相关代码提交推送，不做仅账本提交。
> **2026-09-25 诊断重跑状态：首轮在均匀地图小样本预检因`KeyError: grid`停止，未进入三项完整Validation干预。** 已定位为探针网格元数据只在特征捕获模式下写入的诊断接口错误；修正为每次启用探针均记录当前grid，仍仅在明确捕获时复制完整视觉特征。原checkpoint和约58.57分不变。提交推送后由用户在服务器运行同一只读目标，重新通过全部预检才继续全量干预；失败结果已追加两份账本，不解释为结构负结果。
> **2026-09-25 当前优先项：修正 V1 seed44 epoch3 只读机制诊断（本地代码已准备，服务器结果待运行）。** 先用已有正常 Validation 预测重算评分并核对6259题/832图像簇，按图像簇配对bootstrap（10000次、seed42）比较原V1、修复V0、CoCoOp、Static P20；固定128题前向探针审计地图/共同Value摘要/条件偏移及同图换问题、同问题换条件图像；小样本正常贪心预测必须复现已有结果，且三种干预只改变条件源，才能跑同类型问题错配、跨类型问题错配、均匀地图三项完整Validation。输出独立目录，不训练、不更新参数、不跑Test或其他seed。Windows无AutoDL SSH，本地提交推送后由用户运行服务器入口；收到机器可读结果后再补两份账本和机制结论。旧基线归一化协议仍未知，干预只是checkpoint依赖性而非重训消融。
> **2026-09-24 最新完成状态：V1归一化修正复跑已完成。** `pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed44`固定epoch3 Validation58.57 Overall、90.2080 Yes/No、27.03 Free-form、where66.7482；对原V1约+1.02 Overall。下文“已授权下一次运行”现为历史状态，不再重复启动。当前待办是提取已生成summary的精确分数、新旧V1及既有基线的配对比较、最终训练metadata/诊断；尚无本次配对CI，不复用旧CI。原57.5491偏差版本保留，旧基线协议未知。不新增训练、其他seed或Test。
> **2026-09-24 已授权下一次运行：V1 seed44仅修正累积归一化。** 独立实验名`pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed44`；从头训练，唯一训练改动为初始化后设置`trainer.model_accepts_loss_kwargs=False`。保持V1结构、初值、数据seed42、模型seed44、batch2/累积16、3 epochs、学习率组、AdamW、裁剪1、3% warmup/线性衰减和原图文/生成协议；固定epoch3完整Validation，不跑Test或其他seed。启动前强制读取已通过的K16/K3诊断JSON，核对当前PyTorch/Transformers/Accelerate与审计环境一致，不一致则先重新审计而非直接训练。第一配对参照为旧V1偏差版本57.5491，再列V0/CoCoOp/Static P20并明确旧协议未知。输出独立目录，保留训练loss、裁剪前总范数、裁剪后各组范数、偏移/P20、地图、耗时和显存；新旧loss不可直接按日志数值比较收敛。完成后立即追加两份账本并停止，不自动调整或补实验。当前Windows不能SSH直连AutoDL，本地提交推送后由用户执行给定命令。

> **2026-09-24 已完成前置条件：V1数值审计通过；历史五项协议证据不足。** 同logits有效token平均CE与`outputs.loss`均1.68652809；带/不带窗口`num_items_in_batch=228`的模型loss相同。完整K16原Trainer裁剪前梯度为手工等权参照15.9949倍，单设`model_accepts_loss_kwargs=False`后1.0001倍；DataLoader实际尾K3为2.9981/0.9999倍。数值检查均通过，诊断不执行optimizer step、不重训、不评估。实际审计提交`e42ae4608bcbb93137b3c9e410a565f03800237e`，环境PyTorch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0。历史V0/CoCoOp/Static/QDPT/LoRA seed44产物均未提取到各自当时的提交或运行版本，不能确认同V1协议或判其结果无效；当前源码只提供风险线索。原V1 Validation57.5491保持“梯度累积归一化偏差版本”标记，不修改历史分数。

> **2026-09-24 V1完成状态（历史记录）：** seed44、固定epoch3 Validation已完成，Overall57.5491、Yes/No89.4080、Free-form25.78、where62.8362；输出后缀`20260924_1`，保留梯度累积归一化偏差标记。两份账本已记录完整结果和配对CI。当时下一步为手工CE、完整/尾部累积窗口梯度数值复核，以及旧V0/CoCoOp/Static/QDPT/LoRA实际版本和loss路径审计；前两者已由上条完成，历史部分仍待证据。修正复跑须获得该次运行授权；当前不新增结构扫描、其他seed或Test。

> **2026-09-24 V1只读审计实施中：** 用户明确授权必要的服务器诊断前向/反向，但当前Windows环境无法SSH直连AutoDL；本地完成诊断代码、静态检查和提交推送后由用户在服务器运行，返回JSON和摘要才更新审计结论。诊断以完成的`_20260924_1/checkpoints/epoch_3`为唯一模型来源，复用实际Trainer构造的DataLoader批采样器，检查完整16个和实际尾窗口，不执行optimizer/scheduler更新或真实梯度裁剪。机器可读结果必须含同logits手工CE、带/不带`num_items_in_batch`的loss、每组及整体梯度比较、裁剪副本、参数哈希、源码/版本定位和五个历史seed44产物的证据表。已预备独立的`pathvqa_v1_loss_corrected_seed44`入口，只在显式提供通过审计的JSON时才允许启动；其代码只设置`model_accepts_loss_kwargs=False`，本次不调用、不修改历史分数。服务器审计完成后立即按证据追加两份账本，并把本段改为完成状态。
# QDPT 返修计划：优先解决多随机种子稳定性

> **2026-09-24 最高优先级：V1 loss/梯度累积归一化审计。** 当前已在服务器运行的`pathvqa_v1_visual_selection_prefix_p20_seed44`（输出目录后缀`_20260924_1`）保持原提交和训练配置，完成epoch3与原定Validation；标记为“梯度累积归一化偏差版本”，不覆盖日志。服务器报告Torch2.8.0+cu128、Transformers5.0.0、Accelerate1.12.0，直接forward首批loss3.89144063。先用同一logits和扩展labels核对因果错位有效token平均CE，再在固定参数、相同16个microbatch及末尾实际3个microbatch的窗口中，对照手工等权microbatch均值、现有Trainer路径、仅设置`model_accepts_loss_kwargs=False`的候选路径，核对裁剪前梯度范数和方向，不执行optimizer step。数值通过后才安排单独的修正复跑；不手工再除16、不改Accelerate累积配置、不改为token加权窗口目标。另逐一审计历史V0、CoCoOp、Static P20、QDPT、LoRA的实际运行版本和loss路径；旧结果在未核实前只列风险，不批量宣布失效。数值诊断与后续训练结果按项目规则补两份账本。

> **审计配置补充：** 当前V1训练提交为`4636416ee99768c667377f0c66b5809daf48ffcd`，完整输出为`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_seed44_20260924_1`。本地已追到V0、CoCoOp、Static P20、QDPT的`forward(**kwargs)`封装和Trainer继承路径，说明在Transformers 5.0.0下有同类风险，但这些旧run当时的实际库版本尚未证实；LoRA采用PEFT包装，尤其不能按Prompt封装推断。数值脚本在V1完成后只读检查其checkpoint，并从各历史`train_report.json`/`train.log`提取明确记录的版本和提交；没有版本证据就标记未知，不能把诊断时的当前环境版本追溯到旧run。修正复跑须等待上述全窗口、末尾不足16步窗口和手工CE复核通过，且须由用户明确授权该次服务器训练。

> **当前优先项（2026-09-24）：修复V1首跑误杀并重跑同一配置。** `pathvqa_v1_visual_selection_prefix_p20_seed44` 首次在49/1845步被BF16反算增量的固定0.01阈值错误中止，无checkpoint和Validation分数；这是监控口径问题。仅移除错误阈值、保留该值为描述性日志及有效的有限值/注入范围检查，不改V1前向计算、初始化、优化器或总预算。重新从step0运行model seed44/data seed42、3 epochs、固定epoch3完整Validation，仍不扫配置、不补seed、不跑Test。对照修复V0 56.7503、CoCoOp 57.4053、Static P20 54.8650。

> **V0 v2诊断状态：** 修复后正常基线56.7503；`offset_off`49.2251、`condition_off`51.9412已经写入两份账本。128样本前向探针统计尚未收到，不阻塞已获授权的V1单次实验；未来若回传，再据实补录。

> **2026-09-23 V0问题mask修复v2（已实现，待服务器正常Validation）：** v1已证明边界token虽然位置数一致，但完整prompt会把训练的末尾问号ID30改分词为跨换行ID5267，因此“目标位置ID必须等于训练ID”本身不可成立。v2将条件源与注入位置显式拆开：条件分支始终读取独立分词的真实问题ID，严格复现训练来源；偏移写入完整prefill中与问题字符范围相交的位置，且两边token数必须一一对应，否则立即失败。完整生成prompt和解码协议不变。下一步仍只用原seed44 epoch3 checkpoint运行正常PathVQA Validation并与旧55.6479预测作图像簇配对比较；不运行`offset_off`/`condition_off`、不训练、不评估Test或其他seed。目标仍为`pathvqa_v0_seed44_mask_fixed_validation`。

> **2026-09-23 V0 单次实验已完成：** 独立实现问题引导三层视觉选择＋共同原生 Value＋ADePT 风格真实问题偏移。固定 `r_q=128`、`r_delta=192`、三块各64、depthwise k3＋pointwise 残差卷积、P20＋索引17的S8/A_v10 Visual18；偏移输出层 `Normal(0,1e-4)`、零 bias。PathVQA seed44/data seed42、3 epochs、固定epoch3 Validation 为 **55.6479 Overall**，实核可训练参数 **2,356,675**。结果已计入两份实验账本；下一步只读提取首批梯度/偏移与地图诊断，并对照性能缺口。暂不排 Test、其他seed或候选消融；后续服务器实验须重新获得该次明确授权。

> **2026-09-23 阶段调整说明：** 用户将当前探索重点调整为低参数新接口的可用性与明确性能收益，随后再考虑多 seed 稳定性。此探索不以 59/59.5/60.8 或旧 QDPT 多 seed 门槛作为第一轮硬要求。具体设计见 `QDPT_DESIGN_DISCUSSION_NOTES.md`；V0 配置已在上文冻结，冻结 Q/K 等替代接口仍是未排期候选。下文保留旧返修阶段规则与已完成实验历史；旧规则中的“先稳定再压参/不考虑新接口”不作为本次已授权实现的限制，正式主模型替换仍须另行验证。固定 10% 晚启动路线继续关闭，仅保留为未来新结构的未排期退路。

> 更新日期：2026-09-22
> 当前状态：旧实验计划已完成；返修阶段只聚焦 QDPT 稳定性。
> 当前唯一可执行项：利用现有 checkpoint 定位 seed 方差来源，不先训练新模型。
> 事实来源：完整实验以 `EXPERIMENT_RESULTS.md` 为准，简要结论以 `result.md` 为准。

## 1. 旧计划极简摘要

### 2026-09-23 新接口探索的可选消融（未排期）

- 当前 V0 采用 `QDPT_DESIGN_DISCUSSION_NOTES.md` 的完整公式：轻量问题上下文/池化 → 三层问题条件地图 → 共同原生 Value 的三份摘要 → 分层条件 ADePT 问题偏移。配置与本地实现已获授权；服务器运行另需用户明确授权。
- 用户要求登记的后续候选按笔记 ID 管理，均未排期：A1～A5 为视觉条件/地图/问题引导/卷积/多层必要性对照；B1～B6 为层权重、提前融合、初始化、容量、额外 Prompt 接口和冻结 Q/K 替代；C1～C6 为各层 Value、多槽、后段视觉 Prompt、出口视觉 Prompt、视觉残差及其问题条件版本。等级与触发条件以笔记表格为准，不批量执行。D 类保持归档。

- [ ] 在轻量新建 Q/K 打分器形成可用基线之后，可比较复用对应 ViT 层冻结 Q/K 的替代读取器。用户明确要求保留此项；不是首次主配置、当前不启动。须匹配读取位置、问题条件化、摘要/偏移网络和训练预算，并核实原生归一化、多头及位置处理，分别报告可训练参数与计算成本。具体公平控制仍待设计，不因“复用”预设收益。

上一轮计划已经完成方法冻结、三随机种子复现、PathVQA/SLAKE/电气数据集评估、Prompt 基线、LoRA 参考、机制消融、稳定性分析以及训练吞吐测试。历史过程不再保留在本文件中，完整记录见实验账本。

当前论文方法与边界：

- 最终方法为 Dense D768 Sandwich QDPT，共 7,805,184 个可训练参数。
- PathVQA Validation 三 seed 为 60.7765 / 57.2935 / 59.3865，均值 59.1522 +/- 1.7528。
- PathVQA Test 三 seed 均值为 58.8827 +/- 1.8141；LoRA-r8 约为 59.6628 +/- 0.0232。
- SLAKE Test 上，QDPT 为 76.95 +/- 0.44，LoRA-r8 为 81.82 +/- 0.22。
- QDPT 的明确优势是受控训练吞吐约为 LoRA-r8 的 1.881 倍，峰值 allocated 显存低 18.18%；当前不存在参数量优势。
- Static Prompt Overall 标准差为 0.2244，CoCoOp-style 为 1.1367，QDPT 为 1.7528；高方差是当前条件动态 Prompt 路线的实际缺陷，不是所有 Prompt 方法的共同问题。
- 输出头降秩、增加视觉动态写回、延长训练和追加 Prompt 排列均未得到可靠改进，不再恢复这些旧方向。

旧计划到此归档。历史结果不得通过本文件改写；任何更正只能追加到实验账本。

## 2. 返修目标与优先级

### 2.1 主目标

在不降低 QDPT 多 seed 平均性能的前提下，显著降低 PathVQA 的随机种子方差。

预注册成功标准：

- PathVQA Validation 三 seed Overall 样本标准差从 1.7528 降至 **不高于 0.70**；理想目标不高于 0.50。
- 三 seed Overall 极差从 3.4830 降至 **不高于 1.50**。
- 三 seed Overall 均值相对 59.1522 的下降不超过 **0.30 个百分点**；优先要求不下降。
- Free-form 均值不得出现超过 0.50 个百分点的系统性下降。
- 不能依靠删除低 seed、报告最佳 seed、改变数据划分或根据 Test 选择配置获得稳定性。

若稳定性明显改善但均值下降 0.30 至 0.60，记为灰区结果，不直接替换论文方法；必须结合逐样本配对统计和 Free-form 表现决定。下降超过 0.60 则判定失败。

### 2.2 次目标

稳定版本成立后，尝试在不扣分、不重新引入高方差的前提下减少参数量。

- 第一门槛：参数量不高于现有 7.805M。
- 优秀目标：低于 LoRA-r8 的 7.078M，同时保持主目标中的均值与方差门槛。
- 参数压缩不是本轮投稿的必要条件；任何压缩只允许在稳定版本之后进行一次受控尝试。

### 2.3 当前不作为返修主线的问题

- Static Prompt 为什么能释放冻结 MLLM 的已有能力；
- 视觉证据利用与答案空间校准的详细分解；
- SLAKE 上追平 LoRA；
- 全新 Prompt 接口或完整下一代模型。

这些问题保留为论文讨论或后续研究，不得拖延本轮稳定性返修。

## 3. 总体原则

1. **先定位、后干预**：先利用现有三 seed checkpoint 分析方差来源，再决定最小修改。
2. **只改一个因素**：每次只控制初始化、优化阶段或动态输出约束中的一项。
3. **不从文献挑模块拼装**：近期论文只帮助解释现象，不直接成为候选结构。
4. **优先训练策略和初始化修正**：在现有结构上能解决的问题，不升级为新架构。
5. **先跑极端 seed**：新方案先验证当前最好 seed44 与最差 seed45；只有差距明显收敛且均值不降，才运行 seed46。
6. **不使用 Test 选方案**：开发和稳定性判断只用 PathVQA Validation；最终配置冻结后才运行 Test。
7. **不在 SLAKE 调参**：PathVQA 三 seed 通过后，原样迁移 SLAKE 检查是否引入回归。
8. **完整留痕**：完成、失败和负实验都同时写入 `EXPERIMENT_RESULTS.md` 与 `result.md`。
9. **Windows 为唯一事实来源**：本地编辑、测试、提交和推送；服务器只在用户明确授权具体运行后 fast-forward pull。

## 4. 阶段一：用现有结果定位不稳定来源

本阶段不训练新模型，不修改 checkpoint。

### 4.1 样本级方差地图

对最终 QDPT seed44/45/46 的 Validation 预测进行统一分析：

- 三 seed 预测文本一致率与正确性一致率；
- 三 seed 全对、全错、仅一个 seed 正确、仅两个 seed 正确的样本数；
- Overall、Yes/No、Free-form及 how/what/where/when/why/other 的 churn；
- 按图像簇统计方差，确认波动是否集中于固定图像或固定问题类型；
- 区分真正语义错误、答案格式差异和 Exact Match 表达差异；
- 计算 seed44 对 seed45、seed44 对 seed46、seed45 对 seed46 的 exclusive-correct counts 与配对统计。

目标：确认方差主要是全局性能漂移，还是少数开放题/空间题的能力交换。

### 4.2 训练轨迹与终点表征

统一提取三个 seed 的：

- P20、文本 Anchor、Q10、Z10 与动态 Prompt 的范数轨迹；
- 视觉注意力熵、slot cosine、Cross-Attention delta/query、text delta/anchor；
- P20、Anchor 和生成器参数的有效秩、方向相似性及跨 seed 对齐；
- 训练损失、梯度裁剪频率和各分支梯度范数。

不能仅凭“seed45 范数较小”得出因果结论。需要判断较差 seed 是：

1. 从训练早期进入不同尺度轨迹；
2. 生成了方向不同的动态 Prompt；
3. 视觉检索更加弥散；
4. 静态 P20 与动态分支形成了不同的互相补偿关系。

### 4.3 最小模块交换

先只使用 seed44 与 seed45 checkpoint，执行推理级模块交换：

- `P20_44 + rest_45`；
- `P20_45 + rest_44`；
- `Anchor_44 + generator_45`；
- `Anchor_45 + generator_44`。
- `Visual18_44 + rest_45`；
- `Visual18_45 + rest_44`。

必要时再增加“P20+Anchor整体交换”，但不预先展开完整组合矩阵。

解释边界：

- 换 P20 后性能随 donor seed 转移：静态 Prompt 轨迹是主要来源。
- 换生成器后性能随 donor seed 转移：动态生成器是主要来源。
- 换 Visual18 后性能随 donor seed 转移：Layer17 静态视觉 Prompt 的初始化或优化轨迹是主要来源。
- 所有交换都明显崩溃：主要问题是强共适应，不能归咎于单个模块。
- 交换影响很小：继续检查优化随机性、数据顺序或无法由终点参数解释的轨迹差异。

模块交换只用于诊断共适应，不作为公平性能模型，也不进入主结果表。

执行状态（2026-09-22）：六项交换均已完成。P20与文本Anchor双向交换显著破坏性能，说明文本侧存在强seed特异共适应；Visual18双向交换仅下降0.3036/0.2077，交换后仍保留原seed差距约97%，因此排除保存的`S8+A_v10`视觉Prompt终点张量为方差主因。该诊断不能继续区分P20、Anchor和动态生成器中的唯一根因。

### 4.4 阶段一交付物

- 三 seed 样本级稳定性报告；
- 训练轨迹与终点表征对照；
- seed44/45 最小模块交换结果；
- 一项明确结论：方差主要来自静态起点、动态生成器、视觉检索，还是模块强共适应；
- 两个实验记录文件同步更新。

阶段一没有得到可区分结论时，不直接设计复杂结构；优先补最小诊断。

## 5. 阶段二：按诊断结果选择唯一稳定化干预

本阶段不预先绑定某篇论文或某个模块，只根据阶段一结论选择一条路线。

### 5.1 若主要来自 Static P20 轨迹

优先验证“稳定领域锚点 + 条件增量”的解耦训练：

1. 先按现有 Static Prompt 协议训练 P20；
2. 将训练后的 P20 作为 QDPT 的领域锚点；
3. 第二阶段冻结 P20 或使用显著更低的学习率，只训练条件分支；
4. 每个模型 seed 必须包含自己的完整两阶段流程，不能用一个最佳 seed 的 P20 初始化全部运行后再把结果冒充独立多 seed。

冻结与低学习率只能选择一个作为首次控制，不同时扫描。

### 5.2 若主要来自动态生成器

保持 Prompt 数量、位置和视觉接口不变，只控制一种自由度：

- 统一、数据相关但 seed 可复现的初始化；或
- 对动态残差施加明确的尺度边界；或
- 分阶段打开动态分支。

首次实验只选择其中一项。不得同时增加新损失、低秩头、门控和额外归一化。

### 5.3 若主要来自模块强共适应

优先采用分阶段优化，让静态领域校准先稳定，再训练条件增量。目标是减少 P20、Anchor 和生成器相互代偿，而不是继续增加模块。

### 5.4 若主要来自 Prompt 接口扰动

这意味着问题超出低风险返修范围。只有前述初始化与分阶段优化均失败时，才考虑改变接口；任何长度保持或注意力内注入方案都视为下一代方法，不与本轮快速返修混在一起。

## 6. 阶段三：两 seed 快速门槛

选定唯一干预后，先运行 seed44 与 seed45，保持：

- PathVQA 官方训练与 Validation；
- 数据 seed42；
- 三 epoch 总训练协议，除非干预本身是明确的两阶段训练；
- 相同图像处理、模板、生成设置和评价脚本；
- 不使用 Test。

进入 seed46 的必要条件：

- seed44/45 平均 Overall 不低于当前两 seed 平均 59.0350 超过 0.30 个百分点；
- 两 seed 差距从当前 3.4830 降至不高于 1.50；
- Free-form 不出现两个 seed 同方向明显下降；
- 训练、梯度和参数均有限，无隐藏的 checkpoint 选择或额外调参。

不满足即停止该干预并记录负结果；不连续叠加补丁抢救。

## 7. 阶段四：三 seed 正式稳定性验证

两 seed 门槛通过后补 seed46，并正式计算：

- Overall、Yes/No、Free-form的三 seed mean +/- sample SD、range和worst seed；
- 与原 QDPT 的逐 seed、均值和方差对比；
- 三 seed 合并后的样本级 bootstrap 或分层分析；
- 参数量、训练时间、吞吐和峰值显存；
- 改进是否来自修复最差 seed，而不是牺牲最佳 seed 后机械压缩方差。

只有同时达到第2.1节的均值与方差门槛，才能替换论文主方法。

配置冻结后，对三个 checkpoint 各运行一次 PathVQA Test。不得根据 Test 结果回到 Validation 修改方案。

随后原样迁移 SLAKE 三 seed，只检查明显回归，不针对 SLAKE 调参。电气数据集是否重跑由论文需要决定，不作为稳定性结论的必要条件。

## 8. 阶段五：可选参数优化

仅在稳定版本完成后考虑。目标是减少参数而不破坏已经获得的稳定性。

规则：

1. 只允许一个由稳定化结果直接支持的压缩假设。
2. 先跑 seed44/45；平均下降超过 0.30 或两 seed 差距重新超过 1.50，立即终止。
3. 不重复已失败的简单 R256 输出瓶颈，也不扫描多个 rank。
4. 参数少于 LoRA-r8且性能、方差不下降，视为优秀加分项；否则保留未压缩稳定版本投稿。

## 9. 暂缓的视觉利用诊断

“Frozen Base/Static Prompt × 正确图像/错配图像”的差分实验仍有研究价值，可用于区分视觉利用与答案空间校准，但不再是本轮返修 P0。只有以下情况才恢复：

- 稳定化干预需要判断 Static Prompt 的具体功能；
- 论文审稿意见明确要求机制解释；
- 稳定性问题解决后准备下一代方法。

## 10. 当前执行顺序

- [ ] 审计三 seed 最终 QDPT Validation 预测、summary、diagnostics 和 checkpoint 是否齐全。
- [x] 编写只读的三 seed 样本级稳定性分析，不改模型（待服务器实际运行）。
- [ ] 编写训练轨迹与终点表征对照。
- [x] 按 checkpoint 保存契约实现并完成 seed44/45 的P20、文本Anchor与Visual18双向模块交换。
- [x] 为模块交换加入严格参数来源审计；实际六项运行均通过形状与来源检查。
- [ ] 本地完成静态检查和测试。
- [x] 用户授权后完成服务器推理级模块交换，并将完整结果计入两份实验记录。
- [x] 阶段一现有诊断与首个稳定化控制结果已更新至 `EXPERIMENT_RESULTS.md` 与 `result.md`。
- [x] 首个稳定化控制已停止并关闭：seed45冻结同seedStatic P20后Overall为55.0248，较原QDPT seed45下降2.2687且几乎退化至Static P20基线；seed44因旧checkpoint缺少seed元数据在训练前失败。按止损规则不修该兼容问题、不补跑seed44/46，不连续叠加补丁抢救。

## 10.1 第二个稳定化控制：动态分支晚启动（已实现，待授权运行）

- [x] 在最终Dense D768 Sandwich QDPT上只改变动态分支启动时间：总预算仍为3 epochs、data seed42，不加载预训练P20，不改变结构、Prompt数量/位置、初始化、各组基础学习率或全局3% warmup+linear-decay scheduler。
- [x] 定义文本动态Prompt为`D=A_t+g(t)Delta_theta(I,q)`；前10% optimizer steps取`g=0`，只允许P20、A_t10和Visual18更新。动态生成器参数在这段时间梯度置为`None`，从而不执行AdamW状态、动量或权重衰减更新；之后一次性切换为`g=1`并恢复原联合训练，不重启scheduler、不补步数。
- [x] 已实现启动与边界审计：文本输出头末层权重/偏置必须严格为零；动态分支参数量必须为7,709,952；开启前参数SHA-256必须不变且输出头仍为零；首次开启前原始动态残差与残差/Anchor比必须为零。审计文件同时记录边界前后loss、静态/动态分支梯度、动态残差/Anchor比和视觉注意力熵。
- [x] seed45 epoch3 Validation为57.8048 Overall，较原seed45回升0.5113并通过首轮门槛，因此按预注册顺序继续运行seed44；未评估Test。
- [x] seed44为57.2136；两seed均值57.5092、分差0.5912、Free-form均值25.1595。虽然seed45回升且分差达标，但Overall均值和Free-form均值均未达门槛，稳定主要来自seed44下降3.5629，判定路线失败且不补seed46。
- [x] 关闭固定10%晚启动路线：不扫描比例、不叠加Gate/正则/损失、不评估Test。结果已同步至两份账本；动态边界审计精确值仍待从服务器审计文件提取补全。

## 11. 停止规则

1. 阶段一未完成前，不训练稳定化变体。
2. 一次只运行一条稳定化路线，不并行扫描多种初始化、学习率、Gate或损失。
3. 不通过牺牲最佳 seed、大幅降低均值来制造较小标准差。
4. 不以两 seed 稳定直接代替三 seed 正式结果。
5. 不使用 Test 选择结构、训练轮数或 checkpoint。
6. 不把注意力图、范数或相关性单独当作因果证明。
7. 不因结果不符合预期而更换数据划分、评价指标或后见阈值。
8. 不删除、覆盖或静默修正旧实验；所有更正追加记录。
9. 未经用户明确授权，不在服务器启动训练或推理实验。
## 2026-10-01 五项固定Test串行：代码准备，待用户启动

顺序固定PathVQA原五轮归一化V1 seed44/45/46 epoch5完整Test（不训练）→RSVQA静态Visual18+P20 seed44五轮epoch5 Test→RSVQA原CoCoOp-style seed44五轮epoch5 Test。入口`run_five_task_test_suite.sh`，不加入其他队列，失败即停，无自动重试或关机，不覆盖旧产物。全部GPU由用户执行。

PathVQA seed44绑定账本`pathvqa_v1_norm_fixed_5ep_seed44_20260926_2`；seed45/46账本尚缺精确目录，入口只枚举精确实验名日期/后缀，逐一检查训练报告、归一化、种子、5epochs、原版布局/参数、原Validation成绩及固定epoch5文件，并要求唯一合法匹配；不按最新选。执行前保存绑定清单及权重SHA256，身份缺失或歧义在首项GPU之前停止。

RSVQA两项microbatch4/累积8、有效32，seed44/data42、5epochs/3%warmup线性、显式loss kwargs=False。静态69632参数，原S8/Av10与P20三档LR；CoCoOp873120参数，只P20+原2560→160→2560 Meta-Net，无Visual18/问题条件，LR .3/3e-4。本条覆盖早期建议CoCoOp加Visual18的草案，不实现该变体。复用active过滤、原始答案监督、count区间评分。原LoRA是3epochs，本次和V1是5epochs，比较明确不同预算。

所有产物在`outputs/five_task_test_suite/suite_*`，逐项保存状态、退出码、执行commit、配置/报告、预测、成绩、成本及两账本/计划追加片段。为守Windows唯一源规则，不在服务器修改受Git管理账本；回传后用CPU-only `--import-results`在本机追加，不做仅账本提交。已匹配完整Test结果可复用，严格核验协议并记录，部分/身份不符结果不能跳过。PathVQA三seed报告均值±样本SD；RSVQA两新基线vsV1及V1vs3epLoRA做10000次seed42图像簇配对OA/AA与四类统计。此次未运行GPU，尚无新实验成绩。
## 2026-10-01 五项入口预检兼容修复：待用户重启

首次用户启动在seed44原报告缺`visual_prompt_mode`处停止，未进入GPU，0/5任务完成；失败记录`precheck_failed_20261001_133024_919726`已追加两份账本。最初五轮schema另缺Av10 LR与分组LR，已一并兼容：明确原V1报告/checkpoint method确认原布局，学习率从原训练日志或报告记录的训练commit取证，缺失或矛盾仍停止。CPU回归检查后提交推送，仍用`run_five_task_test_suite.sh`；原顺序、五轮、固定Test、失败即停与不自动关机全部不变。全部GPU由用户执行。
## 2026-10-01 SSH核实后的精确绑定（覆盖此前路径未知状态）

用户授权SSH只读确认，已验证三套真实原五轮V1 epoch5。入口固定seed44=`pathvqa_v1_norm_fixed_5ep_seed44_20260926_2`、45=`pathvqa_v1_norm_fixed_5ep_seed45_20260926`、46=`pathvqa_v1_norm_fixed_5ep_seed46_20260926`，保留逐项元数据和CRC/SHA256审计。CPU真实产物校验通过，RSVQA两套已有Test评分也已复核；不导入torch、不执行GPU、不写服务器源码。兼容修复与精确路径即将本机提交推送；等待用户同步后亲自重启原五项入口，无自动关机。
## 2026-10-09：七轮实验已完成，负结果；剩余一试待选

用户回传5/6/7轮完整Validation及配对，Overall56.4307/55.7437/55.8396，固定epoch7主结果；对原五轮修正版 -2.8439pp，CI[-3.7909,-1.9147]。本次授权结束，覆盖下方尚未运行状态。已补两账本；不追加轮数、重训、seed或Test。保留原五轮修正版及V1；最后一试待用户明确选择。
## 2026-10-09 五轮/七轮既有轨迹CPU对比已完成

精确绑定102158_643548及151030_637257，报告与10张叠加图/机器JSON在pathvqa/outputs/v10_5ep_7ep_cpu_comparison_20261009/，两账本已追加。原五轮/七轮均已完成，覆盖下方历史“尚未运行”。仅读取既有产物；不同调度在前五轮已分岔，七轮末段loss改善不伴随开放回答改善，未证实具体根因。无GPU操作，不补缺失探针、不安排新训练，等待用户决定。CPU分析脚本及账本保留本地，随下一次相关代码提交，不做仅账本提交。
## 2026-10-09：最后一试授权，修正版五轮仅降低P20 LR

用户同意单变量探索：PathVQA model seed44/data seed42，从零5轮，唯一改动P20基础LR0.3→0.1；完全沿用成功修正版5轮结构、初始化、其余组LR（Meta-Net3e-4、S8 3e-5、Av10及其余1e-4）、batch2/accum16、归一化False、3%warmup/五轮linear及clip1。预定实验名 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_p20lr0p1_norm_fixed_5ep_seed44`；尚未实现/运行。保存3/4/5，固定epoch5完整Validation为主结果；对精确绑定的修正版五轮20261009_102158_643548（58.6835）及V1五轮seed44 20260926_2（59.3386）做图像簇配对10000/seed42和五项分组。保留相同曲线诊断并与原五轮CPU对比，不改结构/初始化/轮数/其他LR，不做混合地图候选。实现必须使用独立配置/入口，不修改历史默认值或覆盖产物；所有GPU操作用户执行。失败即停，不追加seed/Test/重试/关机。本次为最后一试，结果回传后补两账本及计划，不自动延伸实验。
## 2026-10-09 最后一次实验：V10修正版五轮P20 LR0.1（已准备，尚未运行）

独立实验 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_p20lr01_norm_fixed_5ep_seed44`，仅P20基础LR .3→.1，从零PathVQA44/42、五轮保存3/4/5、固定epoch5完整Validation，1691043参数。复用原模型/初始化/训练模块；Meta-Net3e-4、S8 3e-5、Av10及其他组不变，batch2/累积16、归一化False、clip1、3%warmup/五轮linear不变。独立薄训练入口和脚本，原默认配置保持。精确绑定修正版五轮102158_643548（58.6835）及原V1五轮20260926_2（59.3386），复用已有配对10000/42、Overall/Yes-No/FF/what/where流程；记录实际组LR与初始化审计。

所有GPU预检/训练/评估用户执行：`bash pathvqa/run_v10_head_fixed_p20lr01_seed44.sh`。独立v10_head_fixed/<新实验>_<timestamp>输出，失败即停，无重试/关机/Test/其他seed。完成后两账本追加，复用CPU曲线比较原五轮（重点早期P20/偏移、层权重、loss、有效地图熵），不新增模型探针。最后一次探索，不自动追加。
## 2026-10-10：最后一试P20 LR0.1完成，停止追加探索

修正版五轮PathVQA seed44 P20 LR0.1 Overall58.3160；对原修正版 -0.3675pp，CI[-1.1936,0.4482]，未获明确收益；对V1 -1.0225pp，CI[-1.8899,-0.1622]。已补两账本，覆盖下方准备/待运行状态。本次为用户指定最后一试，授权已完成，不自动追加训练/seed/Test/关机/重试。V1保留为论文主方案，修正版五轮58.6835为探索结果；学习率根因未证实。
## 2026-10-10 V10修正版跨数据集：SLAKE→RSVQA-LR（准备完成，尚未运行）

用户放弃PathVQA P20 LR0.1方向：删除两份专用入口及共用调度中的low-LR分支，保留历史58.3160记录、预测和checkpoint；代码可由Git恢复，不删除实验产物。新授权仅两项：`slake_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44` → `rsvqa_lr_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44`，均从零44/42、五轮、保存3/4/5、固定epoch5官方完整Test（SLAKE双语），不额外Validation或seed。沿用PathVQA成功修正版模型、初始化、1691043参数、P20 .3/Meta3e-4/S8 3e-5/Av10 1e-4/LN及其他1e-4、batch2/累积16、clip1、3%warmup/linear、归一化False；不是RSVQA旧4/8配置。

最简实现：两个薄训练入口，共用slake.train_v10增加RSVQA已验证Dataset/Collator及预检prompt适配；复用v10-head-fixed加载器/官方评估。RSVQA active过滤、原始答案监督、count官方区间评分不变。用户启动 `bash run_v10_head_fixed_slake_rsvqa_shutdown.sh`；Bash按顺序train→epoch5Test，失败即停、不重试。独立slake/outputs/v10_head_fixed、RSVQA/outputs/v10_head_fixed产物，suite日志/阶段退出码/最终状态与汇总在outputs/v10_head_fixed_slake_rsvqa/<stamp>/。EXIT trap先落盘并sync，再Bash调用/usr/bin/shutdown，成功或失败均立即关机，调用失败日志另存；不使用Python直接exec或十分钟延迟。全部GPU用户执行；回传后补两账本。不自动追加其他任务。
## 2026-10-10：用户自行完成修正版SLAKE/RSVQA-LR，已补录

SLAKE五轮seed44 Overall77.32；RSVQA-LR五轮seed44 OA85.4558/AA85.7081，均20261010_002751_59639输出。成绩已记两账本并纳入比较表；实际train_report、执行身份、成本及配对CI未回传，不推定新GPU审计。用户这两项完成不代表授权继续训练/调参/其他seed；既有最后一试结束边界保持。
## 2026-10-10 LoRA-r2 PathVQA正式Test（入口已准备，尚未执行）

仅复用已完成的五轮seed44/data42 b1a32归一化修正LoRA-r2/alpha4固定epoch5。账本精确目录pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1；不按最新目录猜测。入口 `bash pathvqa/run_lora_r2_epoch5_test_seed44.sh`，CPU核对报告/adapter身份，完整官方Test使用既有lora评估默认协议。独立test_epoch5_<stamp>目录保存预测/summary/config/日志/退出码，不覆盖Validation，不重训、不补seed、不关机。GPU用户执行；结果回传后同步两账本。
## 2026-10-10 SLAKE与RSVQA-LR全attention LoRA-r2（代码准备，尚未运行）

分别 `slake_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44` 和 `rsvqa_lr_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44`。完整照抄已完成PathVQA r2实际策略：从零seed44/data42、r2/alpha4/dropout.05、无rsLoRA/Prompt、visual24 qkv/proj+language36 q/k/v/o共192目标、1769472参数；batch1/累积32、LR1e-4、AdamW wd0、clip1、bf16、workers2、max_length2048、3%warmup/五轮linear、归一化False，保存3/4/5，固定epoch5完整官方Test。不是历史r8三轮或RSVQA4/8配置。SLAKE完整双语有效Train/Test；RSVQA active过滤、原始答案监督与count官方区间评分不变。

最简共享bash调用原pathvqa.train_visual_lora（仅增加SLAKE数据分支），两独立入口 `bash slake/run_lora_full_model_attention_r2_seed44.sh` / `bash RSVQA/run_full_attention_lora_r2_seed44.sh`。本次不添加串行队列或关机，不改V10队列。独立输出各数据集outputs/lora/<experiment>_<stamp>/，训练报告/预测/summary/日志/退出码保留；失败即停，无重试、Validation、额外seed/调参。全部GPU用户亲自执行，回传后更新两账本。
## 2026-10-10：PathVQA LoRA-r2 seed44五轮Test已完成

用户回传Overall57.42/Yes-No89.50/Free-form25.29，6719题/858图，CI[56.13,58.72]；输出为既有20261001_1训练目录下test_epoch5_20261010_095918_1103。覆盖下方“入口准备、尚未执行”状态；本次仅Test评估已结束，已补两账本和比较表。Test配对CI/独占正确数未提供，不自动安排补跑；其他数据集r2既有准备计划保持，不能从本次记录推定已运行。
## 2026-10-10：用户暂存待办清单（仅记录，不构成启动授权）

- [ ] SLAKE与自建电力电气数据集：补未训练Qwen3-VL基座评估，使用各自正式评估划分和一致评分协议。用户原文“slake的电力电气未训练基线”，本条按SLAKE和电力电气两套基线理解；实际split/入口在执行前核对。
- [ ] LoRA-r2：补RSVQA-LR与自建电力电气。RSVQA已有代码准备状态，实际完成情况须以运行报告核实；本清单不将准备视为完成，不追加或替代已存在的SLAKE-r2计划。
- [ ] 可选：LoRA-r2多seed，可做可不做；具体数据集/seed与预算尚未指定，不自动展开。
- [ ] 可选：考虑重新设计并重做C-qmap消融。用户认为原设计不完善，具体修订先讨论；原结果和原定义保留，不能无声替换。可做可不做，尚未授权实现或训练。

本条仅暂存待办，不启动GPU、训练、推理或其他实验，不擅自增加必做项；所有GPU操作仍由用户亲自执行。
## 2026-10-10：电气基座、SLAKE-r2完成；电气r2截图更正完成

- [x] 电气未训练基座：534正确，显示55.974（954有效口径）；输出身份待补。
- [x] SLAKE LoRA-r2五轮seed44正式Test：80.80，2094题，20261010_101607_1852输出；已补账本/比较表。
- [x] 电气LoRA-r2评分一致性：用户截图确认665/954=69.71%、289错误；先前抄录错误已移除。评估完成，不需重训，seed/轮数/产物身份待补。
- [ ] RSVQA-LR LoRA-r2：本次无结果，既有待办保持。
- [ ] SLAKE未训练基座：本次无结果，待办保持。

LoRA-r2多seed与C-qmap重做仍可选，未自动授权；不从本次结果触发新调参/训练。
## 2026-10-10：SLAKE未训练基座完整中英Test已补齐

- [x] SLAKE未训练基座完整中英Test：2094题，Overall45.46，EN53.91/ZH36.79；英文单独记录按用户要求替换，不重复计作新实验。

本条覆盖此前“SLAKE基座待补”的历史状态；基座评估已完成，精确实验名/输出路径/日期/版本/CI仍未提供，不视为需要重跑，不自动新增GPU任务。
## 2026-10-10 SLAKE未训练基座完整Test（入口准备，尚未执行）

最简 `bash slake/run_base_full_test.sh`：原生未微调Qwen3-VL，backend base，不加载checkpoint/Prompt/LoRA，不训练；完整双语官方Test，沿用语言感知短答模板、贪心max32及raw官方评分。独立slake/outputs/base/slake_base_qwen3vl_test_<stamp>/保存预测、summary、日志、commit和退出码。仅用户执行GPU推理，不关机、不重试；结果回传后补两账本。
## 2026-10-10 RSVQA-LR LoRA-r2吞吐配置调整

用户反馈b1a32预计20小时，授权仅RSVQA-LR改microbatch4/累积8，有效batch32；新实验 `rsvqa_lr_lora_full_model_attention_r2_norm_fixed_5ep_b4a8_seed44`。r2/alpha4、44/42、LR1e-4、五轮/epoch5Test、优化器/裁剪/归一化等不变。SLAKE仍b1a32；独立目录保留旧运行，不自动续训。入口不变：bash RSVQA/run_full_attention_lora_r2_seed44.sh。GPU及停止旧进程均用户执行，助手不启动或检查GPU。等效batch不保证优化轨迹逐位相同，不能保证4倍加速或无OOM；失败即停，不自动重试/关机。

## 2026-10-10：CoCoOp-style 100步训练峰值显存待补

用户拟补 PathVQA CoCoOp-style 的100步训练成本测量，用于论文附录A成本表。沿用既有CoCoOp-style结构，记录实际批次配置与PyTorch peak allocated；不以reserved替代allocated。具体启动配置待准备，GPU由用户执行，尚无测量结果。不增加完整训练、评估或其他seed；完成后记录两账本并替换论文待办。
## 2026-10-12 PathVQA LoRA-r2 seed45→46串行正式Test（已准备，未启动）

seed44既有五轮及epoch5 Test不重跑；新增 `pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed45` → seed46。从零，仅model seed变45/46，data seed仍42；完全复用44的r2/alpha4/dropout.05、192全attention目标/1769472参数、batch1累积32、LR1e-4、AdamW wd0、clip1、bf16/workers2/长度2048、3%warmup/五轮linear及归一化False，保存3/4/5、固定epoch5完整官方Test。最简bash直接调用已验证训练和评分模块，不补Validation/调参/其他seed，不改seed44普通入口。

用户执行 `bash pathvqa/run_lora_r2_seeds45_46_shutdown.sh`。独立每seed目录，suite输出在pathvqa/outputs/lora/seed45_46_suite_<stamp>/，保留训练/评估日志、执行commit、run_paths、每阶段退出码及最终已完成/失败/未运行seed状态。失败即停、不重试；EXIT trap先落盘sync，再在Bash显式/usr/bin/shutdown，成功失败均立即关机，调用失败记录shutdown.log。全部GPU用户启动；结果回传后补两账本。
## 2026-10-12：RSVQA-LR LoRA-r2已完成

用户回传五轮seed44 b4a8 OA86.9252/AA87.378，RESULT_ROOT RSVQA/outputs/lora/rsvqa_lr_lora_full_model_attention_r2_norm_fixed_5ep_b4a8_seed44_20261010_150020_9726；CI=None。覆盖此前未运行/未回传状态，已补两账本和表格，不重跑。本次结果不触发模型升级或更多训练；PathVQA-r2 seed45/46与C-qmap重做仍为可选，CoCoOp短测成本及已有预测配对/元数据补齐按既有待办保留。
## 2026-10-12 RSVQA静态基线修正：纯P20（准备完成，未运行）

用户指出旧静态基线含ViT Prompt，不适合作纯LLM P20基线；旧Visual18+P20的84.4362/85.7665及69632参数记录与产物全部保留，不替换或删除。新实验 `rsvqa_lr_static_p20_norm_fixed_5ep_b4a8_seed44`，仅20个LLM前置embedding-row初始化Prompt、51200参数，visual_prompt_length=0，无动态分支，冻结整个骨干。保持旧RSVQA静态基线其余策略44/42、五轮、P20 LR.3、b4a8、AdamW/weight_decay0/clip1、warmup.03/linear、bf16、长度2048、workers2、归一化False；保存3/4/5、固定epoch5完整Test，active过滤/原始答案监督/count官方区间评分不变。

最简复用原StaticPromptTuningModel和训练器，增加RSVQA Dataset分支及可选归一化/保存轮数，不改变旧入口默认值。用户执行 `bash RSVQA/run_static_p20_seed44.sh`；独立RSVQA/outputs/prompt_tuning产物，记录commit/配置、参数量、训练时长/峰值、预测/summary/日志/退出码，失败即停、不重试/关机/额外seed/Validation。GPU用户启动，完成回传后更新两账本。
## 2026-10-12 RSVQA纯P20入口启用自动关机

用户更新执行要求：`bash RSVQA/run_static_p20_seed44.sh` 成功或失败退出时先保存训练/评估日志、stage及退出码并sync，再由Bash显式调用/usr/bin/shutdown，调用失败保留shutdown.log。覆盖此前同入口“不关机”说明；模型及训练参数不变，无自动重试。GPU仍用户执行。
## 2026-10-13 Image-only selection（V1独立消融已准备，尚未运行）

实验 `pathvqa_v1_image_only_selection_norm_fixed_5ep_seed44`，PathVQA44/data42从零五轮；同时断开问题→三层地图Query和问题→层权重，不是旧C-qmap。三个128维FP32共享Query克隆同seed完整父V1 query_heads.bias，三个FP32全局logits克隆layer_gate.bias并softmax；删除问题projection/conv/LN/pool及优化器参数。保留三层Key/合并概率/共同Value、三套LN及2560→64投影、192拼接、输出头、Visual18及P20，真实问句仍完整输入LLM。保留初值逐张量对父V1一致、替换CPU/CUDA RNG不变，启动实数核验1470339（P20 51200/S8 8192/Av10 10240/maps399744/layer_condition506883/output494080）。

继承原训练策略P20 .3/S8 3e-5/Av10及动态保留组1e-4，b2a16、归一化False、clip1/warmup.03/五轮linear；保存3/4/5、固定epoch5完整Validation，分别对原V1五轮20260926_2和旧C-qmap20260930产物配对图像簇10000/42，Overall/Yes-No/FF/what/where，子组探索性。GPU预检固定捕获图像特征交换真实问题，偏移要求完全相等，并核验删除编码器、共享Query/global logits及其余梯度，继承地图熵/尺度/裁剪后梯度诊断及保存重载/prefill-cache预检。无新层/调参/额外seed/Test/重试/关机，GPU用户执行。

独立用户入口 `bash pathvqa/run_v1_image_only_selection_seed44.sh`，独立ablations/<experiment>_<stamp>产物；旧C-qmap不改。本机仅CPU语法/AST参数算术检查，不加载真实骨干；GPU实数和梯度核验留给用户启动预检。成功失败日志/阶段退出码保存，结果回传后追加两账本。
## 2026-10-13 ②LoRA公平性审计、③SLAKE小样本分析完成

已SSH11254纯CPU完成5个实际LoRA运行身份/配置/192目标核验、旧r8优化器字节码补证、失败/选择依据边界、V1与LoRA预算/microbatch差异表；已固定SLAKE2094配对身份、60题seed42分层抽样及逐例读图审阅、多标签计数与6案例。独立产物本机pathvqa/outputs/cpu_lora_slake_audit_20261013/cpu_lora_slake_audit_20261013_v2/及服务器outputs/cpu_lora_slake_audit_20261013_v2/，报告与JSON已同步，服务器源码/运行实验未改。分析源码在本机diagnostics/audit_lora_and_slake_cpu.py、render_slake_review_cpu.py、finalize_lora_slake_audit_cpu.py，暂不提交。

待补：用户说可能另一实例、先跳过的电气r2 seed/epoch/精确路径及SLAKE-r8 81.95实际产物；电气r8 70.96实际产物也未绑定，现有69.92语言-only候选不能代填；旧PathVQA-r8历史loss归一化版本证据；精确超参文献出处及真正搜索依据没有记录，不能包装成完成网格搜索。医学/标注个案需专家核对，若不安排核对则保留不确定，不更改评分、不运行新模型或训练。本次到报告停止，不自动补测。
## 2026-10-13 Image-only selection完成（覆盖此前待运行状态）

用户回传成功：PathVQA44/42 epoch5 Validation57.7728，对V1总体-1.5657pp/CI[-2.4046,-0.7351]，对C-qmap -0.9586/CI[-1.8153,-0.1258]，两账本完整追加。输出pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_image_only_selection_norm_fixed_5ep_seed44_20261013_110855_1161。单seed与容量变化限制保留；无需自动补seed/Test/变体/重试。预检实测、运行commit/库版本及成本待现有报告补证，不补跑模型。账本保持本地留待下一次相关代码提交。
## 2026-10-13 V20探索：更深三层（已准备，尚未运行）

用户确认只探索前述优先方案：完整V1的读取层代码5/11/17→7/15/23（自然8/16/24），仍三张图分别读取同一native merger Value、各自LN/64投影/层权重、192拼接/共享P20偏移；不是V10融合，也不加第四层。Visual18仍索引17，结构维度/1864963参数及原训练配置不变。独立类VisualSelectionPrefixV20Model/method名与读取层元数据；默认V1常量不变，加载时严格核对版本和层号，不错读原V1。GPU启动构造同seed父V1逐张量审计全部初值（包括输出头），恢复随机流后构造V20；只读层不同，保留原真实Train预检/有限梯度/原图网格/单次prefill/save-load/cache审计和map7/15/23诊断。

实验pathvqa_v20_deeper_three_l7_15_23_norm_fixed_5ep_seed44，44/42从零五轮/b2a16/归一化False、原组LR/clip1/warmup.03/linear，保存3/4/5，固定epoch5完整Validation，对V1五轮59.3386配对图像簇10000/42，Overall/Yes-No/FF/what/where，子组探索性。用户入口bash pathvqa/run_v20_deeper_three_seed44.sh，独立pathvqa/outputs/v20/<experiment>_<stamp>/产物；失败即停，无Test/自动关机/重试/其他seed/第四层方案。V1论文主版本保持不变；结果回传后更新两账本。
## 2026-10-14 V20已完成，负结果（覆盖此前待运行）

用户回传PathVQA44/42固定epoch5 Validation57.8846，对原V1-1.4539pp、配对CI[-2.2767,-0.6460]，下降集中FF/where，已同步两账本。独立输出pathvqa/outputs/v20/pathvqa_v20_deeper_three_l7_15_23_norm_fixed_5ep_seed44_20261013_170205_10331。V1论文主版本不变；本轮结束，不自动补seed、四层、换其他层位、Test或调参。运行commit/初值与梯度/缓存预检、成本待既有JSON补证，不补跑模型。账本保持本地，留待相关代码提交。


## 2026-10-14 最后一试：原V1读写投影LR3e-4（已准备，尚未运行）

用户确认以原五轮V1 PathVQA44/42从零训练，仅value_blocks三套2560→64投影与prefix_output 192→2560含bias的基础LR由1e-4改3e-4。optimizer单独拆value_projection，LN/问题层门控仍1e-4；maps/question_context/P20/Visual18及初始化、1864963参数、5/11/17层、batch2累积16/归一化False/clip1/warmup3%/linear不变。保存3/4/5，固定epoch5完整Validation，与精确绑定原V1 59.3386按图像簇10000/42配对。入口bash pathvqa/run_v1_read_write_lr3e4_seed44.sh；独立目录，不使用V20/V10，不跑Test/其他seed/重试/自动关机。全部GPU用户执行。保留原模型参数分组审计，新增优化器分组唯一覆盖核验及实际LR/裁剪后分组梯度日志；CPU检查不代替真实预检，成绩待回传。

## 2026-10-14 SLAKE原V1读写投影LR3e-4（已准备，尚未运行）

用户确认迁移本次读写LR探索：原V1模型44/data42从零五轮，仅value_blocks与prefix_output LR3e-4，其他组/初始化/结构1864963参数/5,11,17层/Visual18/P20/batch2accum16/归一化False/clip1/3%warmup linear不变。完整中英Train，保存3/4/5，固定epoch5完整双语Test；绑定slake_v1_norm_fixed_5ep_seed44_20260928的75.55，复用预测图像簇10000/seed42配对，分项探索性。入口slake/run_v1_read_write_lr3e4_seed44.sh，独立产物，失败即停，不自动关机/重试/Validation/其他seed或调参。GPU用户启动；结果回传后同步账本。

## 2026-10-14 SLAKE V1读写LR探索已完成（覆盖此前待运行状态）

固定epoch5完整双语Test2094题：77.793696，对原V1 +2.244508pp，图像簇10000/42配对CI[0.740398,3.790787]，净增47题；两账本已记完整分项、解释边界与精确产物slake/outputs/visual_selection_prefix/slake_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261014_131109_40238。原主V1与历史结果保留，LR变体作为单seed/Test探索结果；本轮停止，不自动追加GPU任务、seed、调参或训练。实际训练commit/版本、参数与梯度预检、成本待用户既有报告补证；账本本地留待相关代码提交。

## 2026-10-14 PathVQA论文案例任务完成

用户明确一次性GPU授权后，CPU候选8图95题与原图审核，固定3图9题再导出地图；10次小前向含独立同题重复，确定性差0，完成3组图版/原始概率/对照回答/JS与权重统计及中英文说明，pathvqa/outputs/paper_cases_20261014/。完整原Test复用59.8006，原checkpoint和预测保留，临时AGENTS例外已移除；任务停止，所有后续GPU恢复用户执行。稿件插入与医学专家审阅尚待用户选择，不自动编辑论文。
## 2026-10-14：拟定V1/V20同前1000题三层使用审计

用户提出前1000样本三层统计并对比8/16/24实验。绑定V1原五轮seed44 20260926_2与V20五轮seed44 20261013_170205_10331，分别代码层5/11/17和7/15/23（自然8/16/24）。推荐统一官方Validation固定顺序前1000题，保存ID/顺序/image_id与清单hash；实际覆盖图片/题型分布报告，前缀样本作为诊断集。两模型同ID/图像/问句/预处理及固定epoch5，复用既有回答，仅问题条件prefill导出，由用户亲自执行GPU。

统计三层beta、有效merger地图熵/偏离均匀、空间top概率、问题对地图变化，以及每层加权64维块/输出偏移分量；使用b_l=W_l ReLU(beta_l projected_summary_l)精确分解，输出bias单列。记录分量范数、范数占比和层间余弦，观察输出方向抵消；比较uniform-Value摘要的分量差异，所有反事实均只作为表征诊断，不重新生成回答。1000题逐题数字+分位数/题型及正确错误分组；原始局部向量数据不足处留待用户prefill导出，助手仅实现CPU/准备启动命令，无GPU。尚未实现或运行，不做删层重训/新Test/V20调参。



## 2026-10-15 状态更正与取消

- RSVQA-LR纯P20：完成。用户回传五轮seed44正式Test OA84.5162/AA85.4137，精确实验名和产物见两账本；本条覆盖2026-10-12准备状态，论文已换入正式结果。
- PathVQA LoRA-r2 seed45→46：用户明确取消，多seed扩展停止安排；既有入口与历史记录保留，本条覆盖此前串行待执行计划。
- PathVQA LoRA-r2 seed44 Test：已完成57.42；与V1的Test配对统计保留为可选CPU分析，尚未回传。

## 2026-10-15 PathVQA r2 seed44 Test配对完成（覆盖此前可选待补状态）

已精确定位r2 test_epoch5_20261010_095918_1103，与原V1固定epoch5正式Test按6719题/858图像核对并完成10000/42图像簇配对：V1−r2 +2.3813pp，95%CI[1.4990,3.2740]。完整分项、独占数、来源hash与报告已保存pathvqa/outputs/test_paired_v1_r2_20261015/并同步两账本。CPU读取/统计，无GPU/训练/评估重跑；seed45/46继续保持取消。账本本地待相关代码提交。

## 2026-10-15 三checkpoint三层使用审计（代码准备，GPU导出待用户启动）

固定原V1五轮seed44目录20260926_2、读写LR3e-4实验唯一经报告/实际优化器组验证的20261014_092451_34346、V20五轮seed44目录20261013_170205_10331，均epoch5。读取层5/11/17、5/11/17、7/15/23；实际Validation整体59.3386/58.8752/57.8846仅复用。官方Validation原始顺序前1000题，CPU从Parquet核验RGB指纹/问题/参考及三份预测一致，保存清单SHA256、图片数/题型分布；独立outputs/v1_three_branch_audit_20261015/，完整源身份binding.json。

新导出diagnostics/audit_v1_three_branches.py仅export阶段懒加载Torch；用户串行运行pathvqa/run_three_branch_audit.sh。每题单次eval prefill、真实问题独立分词、原答案/正确性复用；读取真实merger概率、门控、原始/LN/投影/加权64维块，分块输出矩阵精确b_l=W_l ReLU(beta_l projected_summary_l)，bias独立，重建FP32atol1e-5/rtol1e-4并记录绝对/相对误差。同次前向native Value均值经过同LN/投影/gate/head构建uniform表征控制。GPU全部用户执行，助手仅CPU源编辑/检查/服务器核验与统计；失败即停、独立目录不覆盖、不自动重试/关机/训练/评估/Test。

CPU后处理diagnostics/analyze_v1_three_branches.py：所有三层/题型/对错/联合分组的均值中位P10P90、gate<.01/.05/最大权重频率及图片覆盖，真实合并地图熵/TV/最大概率倍率，块/分量范数与范数占比、层间余弦、bias/抵消、真实对uniform分量差；同图不同问的JS和gate变化按问题对统计、重复文本对排除。范数占比仅表征指标、零向量标缺，原顺序子集及对错分组/同图pair依赖限制保留。逐题NPZ/JSONL、分位数CSV、三组对比PNG与简短报告。用户GPU导出后助手继续CPU分析、回传Windows及两账本/计划；当前诊断尚未运行，禁止提前写分支结论。完成后的账本留待下一次相关代码提交。
## 2026-10-15 三分支审计CPU预核验完成，GPU尚未执行

服务器20976端口只读核对三份训练报告、checkpoint配置、优化器实际LR日志、完整Validation预测；读写LR唯一合格目录pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261014_092451_34346。CPU生成outputs/v1_three_branch_audit_20261015/manifest.json及binding.json，已复制Windows pathvqa/outputs/v1_three_branch_audit_20261015/。官方原始前1000题共122图，题型what428/other1/yes-no475/where79/how14/why1/when2；答案Yes-No475/Free-form525；manifest SHA256 5cc1c48c508266aed345ad98cdeb8f88a39ba74a261a16f85e9c6e8806e9d861。三份原Validation Overall59.3386/58.8752/57.8846。CPU数学分解、懒加载GPU隔离、零向量口径、合成1000题/三模型分析与绘图管线检查通过；真实模型prefill和重建误差待用户串行导出。用户命令bash pathvqa/run_three_branch_audit.sh outputs/v1_three_branch_audit_20261015。当前阶段无GPU操作及分支使用结论；导出后助手按本次授权继续CPU后处理和同步，完成后再更新两账本，账本改动留待下一次相关代码提交。

## 2026-10-15 三分支主审计完成；原始张量镜像同步中

用户GPU导出三模型各1000题成功/exit0，三份manifest hash一致，权重hash不变；助手按授权完成CPU分析与模板/门控分层统计、四张对比图、中文解读，已将报告/逐题机器统计/分位数CSV/4图/身份记录同步Windows pathvqa/outputs/v1_three_branch_audit_20261015/。原V1中层最大gate52.9%、平均输出范数占比52.89%，where组低使用；LR/V20中层使用更高，详细结论和边界见两账本及interpretation.md。原始556M目录tar低速后台下载，finish_raw_sync.py等待对应SCP结束后校验579031040字节与原SHA256并补齐3000 NPZ；raw_sync_status.json当前downloading，最终镜像状态待确认。主分析完成，后续仅当前文件传输/CPU校验解压，无GPU/新训练/评估。两账本和计划保留本地至下次相关代码提交。

## 2026-10-15 原始张量本机同步已由用户取消

用户要求停止原始张量下载并删除本地原始包。本次已停止对应SCP与自动校验解压辅助进程，移除本机未完成tar（85229568字节）、head_transfer_check.npz（1843502字节）及同步辅助脚本。报告、图表、逐题JSON/CSV和分析结果保留；服务器原始NPZ保留，可作为恢复来源。此前“原始张量镜像同步中”状态由本条更正为“用户取消，本机原始文件已清理”，后续不自动下载该原始包。账本改动留本地。

## 2026-10-15 V1读写头LR3e-4三任务串行：代码已准备，待用户启动

变体沿用V1命名read_write_lr3e4，仅value_blocks与prefix_output基础LR升至3e-4；模型、初始化、其他组LR及各数据集原五轮V1协议保持。严格顺序RSVQA-LR seed44（batch4/累积8，固定epoch5 Test）→PathVQA seed45（batch2/累积16，固定epoch5 Validation）→SLAKE seed45（batch2/累积16，固定epoch5双语Test）；全部data seed42、从零五轮、保存3/4/5、归一化修正。参数仍1864963。复用原共享训练与官方评分入口，不增加模型模块。

用户启动bash run_v1_read_write_three_tasks_shutdown.sh；独立时间戳目录保留训练与评分日志、配置和commit。失败即停，保存退出阶段/退出码后sleep 600，再由Bash执行/usr/bin/shutdown并记录调用返回。普通单项入口run_v1_read_write_lr3e4_single.sh保持无自动关机。仅进行本机Bash语法检查，所有GPU操作由用户执行；尚无新分数，回传结果后补两份账本。

## 2026-10-16 读写LR三任务完成回报及后续

RSVQA44 Test85.7657、PathVQA45 Validation59.2427、SLAKE45双语Test76.93，三项completed/exit0；两账本已记用户回传来源、全部分项及输出目录。此前“尚无新分数”状态由本次完成记录更新。后续建议保持同配置补PathVQA seed46五轮Validation和SLAKE seed46五轮双语Test，并以既有预测完成同seed图像簇配对CI；GPU均由用户执行。本次仅CPU记账，未追加启动任务。原始审计张量下载保持用户已取消状态。

## 2026-10-17 读写LR后续计划更新

PathVQA seed46五轮Validation完成，59.64/FF28.75，三seed已齐，两账本同步。遵照用户最新决定，SLAKE seed46从后续计划移除，现有44/45作为主结果及补充验证保留。建议冻结读写LR3e-4，下一步准备其PathVQA三seed固定epoch5 Test及已有预测配对统计，作为主配置切换确认；此条仅记录建议，尚未启动GPU或创建新运行。所有GPU继续由用户亲自执行。
## 2026-10-17 V1读写头LR3e-4三seed固定epoch5正式Test：已准备，待用户执行

用户要求对read_write_lr3e4版PathVQA seed44/45/46统一Test，仅评估既有五轮epoch5；不重训。绑定精确目录：seed44 pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261014_092451_34346；seed45 pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed45_20261016_024534_10401；seed46 pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed46_20261017_104312_1230。全部启动前读取train_report/模型配置核验seed、五轮、split18、三层5/11/17、1864963参数、读写LR3e-4及归一化修正，保留训练提交。

入口bash pathvqa/run_v1_read_write_three_seed_test.sh，用户执行所有GPU推理。独立outputs/pathvqa_v1_read_write_three_seed_test_时间戳/保存binding、命令、逐seed日志、完整Test预测/summary与退出状态；失败即停。完成三项后three_seed_summary.json保存逐seed和Overall/YN/FF/题型均值及ddof=1标准差。默认不关机，不覆盖旧Test或Validation，不择优。本机仅CPU语法检查；结果待回传后更新两账本。


## 2026-10-17 新LR PathVQA三seed Test已完成

用户回传固定epoch5 Test44/45/46，均值59.0316±.2424，两账本已更新。此前“准备三seed Test”事项由本条更新为已完成。后续仅优先补CPU产物身份与新旧同seed图像簇配对统计、统一正式表；SLAKE46按用户决定省略。主配置选择依据包含PathVQA均值接近且观察波动缩小及SLAKE/RSVQA收益；新旧消融和案例按真实checkpoint/LR分别标注。此轮仅CPU记账，无GPU或新实验启动。


## 2026-10-17 论文最终配置与剩余CPU核验

论文按用户确认采用读写头LR3e-4最终配置，并列保留LR1e-4基础配置及其完整证据。待已有产物可访问时，CPU核验新配置三seed Test精确路径、summary与元数据，并计算最终配置seed44对LoRA-r2的Test配对区间。2026-10-17本轮SSH两项已知端口均连接拒绝，未实施统计；本条仅保留CPU核验事项，无新训练/推理/额外seed计划。


## 2026-10-18 组件消融扩展暂缓

用户确认：跨数据集组件消融与多seed组件消融均因计算预算受限暂缓。现有组件证据保持PathVQA seed44基础配置Validation，完整模型多seed与跨数据集结果各自用于对应评价。后续在投稿后、准备审稿回复期间，根据资源与审稿意见补充；当前不安排或启动新训练、推理及额外seed。论文消融章节末尾已同步研究范围及后续验证方向。
## 2026-10-19 最终读写LR3e-4配置四项消融：准备完成，待用户启动

以pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261014_092451_34346为精确父配置及配对参照（Validation58.8752），按c_qmap→c_image_only→c_no_visual→evidence_token串行。复用全部已有消融模型、初始化/梯度/生成预检，仅扩展共享Trainer对这四种完整读写头模式的LR3e-4支持；原默认LR和旧入口保持。value_blocks与prefix_output=3e-4，其余P20=.3、S8=3e-5、Av10与保留动态组=1e-4。

共同PathVQA model44/data42，从零五轮、batch2/累积16、3%warmup与linear、clip1、修正归一化、保存3/4/5、固定epoch5完整Validation；不跑Test/其他seed/重试。C-qmap预计1815811参数，保留问题层门控；Image-only预计1470339参数，删除问题编码器，地图Query及层logit全局共享；C-noVisual预计1846531参数；B预计1864963参数，完整生成头产生b，使用[P20;b;原生chat]的21位置，无额外可学习token基底。实际参数/共有初值/分支梯度等沿用已有用户GPU预检。

入口bash pathvqa/run_v1_read_write_ablation_suite_shutdown.sh。独立suite与逐任务输出、日志、commit、runs.tsv、阶段/退出码；每项固定epoch5评分及相对最终V1图像簇配对CI10000次seed42。失败即停，成功或失败保存状态后sleep600再由Bash调用/usr/bin/shutdown，记录调用返回。GPU均由用户启动，本机只做CPU语法检查；本次无新结果，回传后更新两账本。旧消融作为基础LR1e-4历史记录保留。

## 2026-10-20 已完成：SLAKE最终LR V1 seed44与LoRA-r2 Test配对及错误审阅

28421服务器只读同步两套固定epoch5评分产物/训练报告和官方Train/Test JSON；本机CPU核验完整2094题/180图及官方评分，配对图像bootstrap10000次seed42。结果V1 77.793696 vs r2 80.802292，差−3.008596pp，CI[−4.405941,−1.657108]，V1/r2独占69/132。按旧规则重新固定40r2独占+20V1独占，52原图全部查看，逐题证据、不确定项、多标签计数及六代表案例已完成；保留基础LR旧审阅。Windows slake/outputs/cpu_final_lr_vs_r2_20261020/集中保存绑定/数据哈希/完整机器统计/报告/图像。两账本同步；任务到报告停止，无GPU、新训练、新推理或调参。


## 2026-10-20 已完成：四项高LR消融与论文设置统一

2026-10-19准备的c_qmap、c_image_only、c_no_visual、evidence_token已由用户完成五轮固定epoch5 Validation，Overall依次58.4119/58.4438/58.9871/58.6835，参照完整58.8752，四项Overall配对区间均跨零。已有summary/train_report及where分组审计已本机CPU读取，完整记录补入两账本。该四项事项更新为已完成。

按用户2026-10-20决定，论文PathVQA主结果、多seed、消融与案例统一采用读写LR1e-4；SLAKE、RSVQA-LR采用3e-4。两LR结果和高LR四项消融完整保留附录。PathVQA主配置对r2可复用已完成的Test配对，不再将高LR PathVQA对r2的CPU配对作为当前投稿必补项。跨数据集及多seed组件消融继续按计算预算暂缓。本次只编辑论文和补录已有结果，无GPU或新实验。
## 2026-10-20 已准备：最终LR C-noVisual补seed45/46

用户要求检验移除Visual18后成绩；复用已有c_no_visual模块及读写LR3e-4优化器，新增最简独立bash串行入口pathvqa/run_v1_read_write_no_visual_seeds45_46.sh。PathVQA model45→46/data42、从零五轮、batch2/累积16、原初始化/其余LR/3%warmup/linear/clip1/监督与mask保持、归一化False、保存3/4/5、固定epoch5完整Validation；实际参数审计沿用1846531。启动前CPU核验两个精确同seed完整最终LR V1产物，评估后各自图像簇配对10000次seed42。

独立输出与runs.tsv/阶段退出码，失败即停、无自动重试、Test或其他配置；本次未要求关机，入口保持开机。所有GPU由用户执行，本机只Bash语法检查。已有seed44消融58.9871保留，回传45/46后统一比较三seed完整总体/分项，不根据单seed或where模板子组决定移除模块。



## 2026-10-21 论文统一新LR及待办

三个数据集统一读写头LR3e-4，历史1e-4只留附录成绩表。已落实用户接受项2/3/4/7/8/10；学习率数值集中表格。20261020准备的C-noVisual seed45/46由用户回传完成，三seed均值58.8326，完整59.2533，本条更新为已完成。

主消融表与解说（项5/6）保持待讨论状态；C-qmap、Image-only、B是否补seed45/46尚未确定，不启动实验。C-static和A移除了此次调整LR的参数组，可核对后复用；A的旧配对CI已撤下，需按当前完整模型重算。

项9待办：
- [ ] 当前新LR模型重新导出心脏与烧伤案例的热图、层权重和回答（GPU仅用户执行）。
- [ ] 使用已有新LR统计更新Discussion及分支附录，清理旧LR读出数字。
- [ ] PathVQA常规分项表换成新LR数据，与主结果一致。
- [ ] 新LR PathVQA seed44对LoRA-r2 Test CPU配对统计，替换旧模型2.3813pp及其区间。
- [ ] A对当前完整新LR模型、C-static对当前完整模型的CPU配对区间。
- [ ] 得到最终消融呈现决定后同步摘要/贡献/结论与全部表格，做全文配置一致性复核。

当前PDF为分步修改的工作稿，主消融和案例仍含待更新内容。跨数据集消融继续按计算预算暂缓。


## 2026-10-21 已确认待补：新LR三seed消融与占位结论

用户同意将其余消融补seed列为待训练，论文加入【待补】表格单元格及【待验证结论】条件性草稿。统一PathVQA、读写头3e-4、model44/45/46、data42、五轮固定epoch5 Validation，完整模型复用已有三seed。所有GPU操作仍由用户执行，本次只编辑稿件及计划，未启动训练。

- [x] 优先：Image-only seed45、46已完成（2026-10-22回传：55.9355／57.7409）。
  - 入口：`bash pathvqa/run_v1_read_write_qmap_image_only_seeds45_46.sh`；顺序Image-only45→46→C-qmap45→46。五轮固定epoch5完整Validation，batch2/累积16、data42、读写头3e-4及既有归一化保持，保存3/4/5；逐项对同seed完整V1配对10000次seed42。独立输出/日志/退出码，失败即停、无自动重试或关机；全部GPU由用户执行。本机仅检查Bash语法，尚无新成绩。
- [x] 优先：C-qmap seed45、46已完成（2026-10-22回传：59.1948／59.7380）。
- [ ] 【暂缓，投稿后视资源及审稿意见补充】次序随后：B独立证据token seed45、46（新增2次训练）。
- [ ] 【暂缓，投稿后视资源及审稿意见补充】后续补齐：C-static seed45、46；seed44核对后复用。
- [ ] 【暂缓，投稿后视资源及审稿意见补充】后续补齐：A去瓶颈映射 seed45、46；seed44核对后复用。
- [ ] 所有结果统一汇总三seed均值/样本SD、分项及逐seed图像簇配对区间，替换占位结论。保留全部已完成seed44分数，按实际结果核定草稿。

评审第9项：论文已统一新LR，分数据集选择路线结束；第11项由历史低LR Image-only扩展更新为当前新LR下的Image-only seed45/46。

评审第12项扩展待办（按资源与审稿意见安排，暂缓执行）：
- [ ] 保留问题编码器/全部参数，用常量输入或错配问题替换真实问题信息的训练对照，检验问题信息作用。
- [ ] where语义标注与C-qmap多seed基础上的题型分析，空间证据另行设计。
- [ ] 地图/门控替换或遮挡干预。
- [ ] 全局汇聚与选择性汇聚的统一结构融合对照。
- [ ] 跨数据集组件消融、LoRA-r8五轮、单层对多层对照（扩展项）。

第10项继续讨论：完整QDPT1864963参数、Image-only1470339参数，差394624。三seed用于检验完整配置收益的重复性；等参数问题信息对照属于上列机制扩展。CoCoOp-style原生生成路径仍接收问题，差异限定到新增提示条件分支。


## 2026-10-22 四项优先消融已完成

Image-only45/46、C-qmap45/46已由用户完成并回传成绩与配对CI，两账本已追加。此前准备入口和未运行描述由本条更新为完成。按现有计划，剩余训练B、C-static、A各seed45/46，共6次；完整QDPT、C-noVisual、Image-only、C-qmap均已有三seed。待将本轮新分数填入论文占位表并按实际结果重写条件配置结论；保留参数容量与题型差异。全部GPU由用户执行，本轮只CPU记账和汇总。原案例导出、分支更新、PathVQA新LR对r2配对及A/C-static区间等待办继续有效。


## 2026-10-22 已完成：Image-only与C-qmap三seed填表
论文主消融表已填入Image-only57.3734±1.2939、C-qmap59.1149±.6667；替换对应预期占位结论为实测配置比较与题型解说。完整59.2533±.3836，平均差1.8799/.1384pp；区间方向已统一为完整减Image-only。其余C-static、A、B占位继续保留。全程CPU编辑编译，无GPU。


## 2026-10-23 已准备：独立精简V1 / PathVQA

后续调整：用户要求精简版仅保存epoch5；回调、train_report的saved_epochs及README已统一为[5]。原正式实验入口及历史checkpoint保持原样，未执行测试或GPU操作。

新建`QDPT_V1/`：`model/`仅含原Visual18/5-11-17选择/共同Value/条件P20，`pathvqa/`含Parquet、真实问题独立分词、原答案监督和raw精确匹配评分；根`main.py`提供run/train/eval。硬编码model44/data42、五轮、batch2/累积16、3%warmup/linear/clip1、原分组LR及读写头3e-4、Trainer归一化False，保存3/4/5，固定epoch5评分。移除诊断、消融、兼容与预检。训练参数无CLI覆盖，路径/动作/评估划分可指定。按用户要求不执行测试、训练或推理；当前数值等价及参数实测均未运行验证，论文历史成绩继续绑定原正式入口。目录自含README/requirements/.gitignore及独立Git，源码同时随主项目相关代码提交保存。

## 2026-10-22 执行中：投稿证据包与六题案例

按server_handoff_20261022.md精确绑定三seed正式Validation/Test、三类消融与单seedA/B/C-static/r2；只读CPU核验、全题型图像簇配对、均值/样本SD及当前LR分支统计。用户本次单独授权助手执行固定心脏/烧伤六题的新LR seed44 GPU prefill与地图导出，完成后该例外失效。新脚本本机实现检查、提交推送后服务器快进同步；独立输出、小型报告/案例回传，原预测/权重/原始NPZ保留服务器。无训练或额外seed。

完成状态（2026-10-22）：19套既有评分/训练产物身份及逐题官方评分已核对，Validation四配置三seed和正式Test三seed分项已提取；9组多seed消融及A/B/C-static、Test r2配对均重算，10000次seed42、方向完整减对照（NumPy PCG64，历史Random区间独立保留）。A/C-static既有seed44保留组LR及初始化审计可复用；已有新LR前1000题分支表/图已提取。六题prefill导出18图，答案复用Test，心脏/烧伤两组PNG/PDF及英文图注完成，Windows/服务器独立目录`outputs/paper_final_evidence_20261022_01/`。GPU进程已结束，单次例外失效。此任务到产物交付停止，论文正文替换由后续稿件任务处理；六次暂缓训练继续暂缓。

## 2026-10-22 决定：暂停剩余6次训练，先完成现有证据整理

用户明确暂缓B、C-static、A各seed45/46，共6次训练；当前不准备自动执行、不启动GPU。现有seed44结果继续报告。正文采用计算预算限制说明，多初始化验证和系统性超参搜索留待后续扩展；不把尚未扫参写成已证实的消融波动原因。

论文已撤下这三项的训练占位及预期三seed结论。主三seed消融表保留完整QDPT/C-qmap/Image-only/C-noVisual；C-static移入单seed附录，与A/B共同报告。后续先完成服务器侧已有产物读取、CPU配对/分项汇总、已有分支统计与用户执行的6题案例地图导出。详细清单见sn-article-template/server_handoff_20261022.md。

## 2026-10-22 已完成：投稿证据包写入论文

已将`outputs/paper_final_evidence_20261022_01/`的现有结果写入`sn-article-template/new qdpt-sn.tex`：更新PathVQA seed44 Test分项及对r2的配对统计，统一三seed汇总的整数计数精度；补充五类Validation分项和13组Overall配对结果；A/C-static使用已核验的同协议对照及新参照区间；Discussion与分支附录采用当前模型统计。心脏和烧伤六题的18张地图、层权重与回答已用于正文和附录图，保留固定案例及错误答案，并按实测变化幅度改写解说。旧学习率结果留在单独对照表，历史产物保持原样。以上补数、案例及分支统计的稿件占位已完成；B/C-static/A各seed45/46和此前列出的机制扩展继续按计算预算暂缓。本次执行为本机CPU编辑、制图及编译。

## 2026-12-15 单次实验七已完成

`qdpt7_no_instruction_seed44_epoch5_20261215`。用户启动正式 V1 seed44 epoch5 的 PathVQA Validation 无短答指令评估，已与原始预测逐题配对并记录在 EXPERIMENT_RESULTS.md 和 result.md。本次仅此一项。

## 2026-12-15 实验七的四组基线，用户单次授权串行验证

仅 PathVQA Validation seed44，依次 LoRA-r8 epoch3、CoCoOp-style epoch3、LoRA-r2 epoch5、Static P20 epoch3。各用既有正式权重，移除短答指令，匹配原版 raw、最多 32 token、temperature 0。复用已有含后缀基线和 QDPT 实验七，按同题同图比较各自涨幅及 QDPT 相对差距变化。独立结果目录 `pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/`。只执行这四次推理。

## 2026-12-15 实验七四组对照已全部完成

PathVQA Validation seed44 四组按计划串行完成，退出码均为 0。北京时 10:23:11 至 11:20:44。本次授权结束。五种方法去掉短答指令均涨分，QDPT 涨幅最小，对 CoCoOp 和 Static P20 保持领先，LoRA-r2 的点估计反超 QDPT。固定单种子验证集的探索性比较，保留原投稿协议。详见 [五组配对汇总](pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/comparison.md)。

## 2026-12-15 阶段一，PathVQA V1 逐题答案监督，待用户启动

`pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44`。执行 `bash run_stage1_pathvqa.sh`，结果在 `pathvqa/outputs/阶段一/<实验名>_<时间>_<PID>/`。保留原始问题和全部原始答案，输入序列不变。仅在本次训练开启 `--answer-90-10`，去掉两侧模板换行的监督，每题 0.9 × 正文 token 平均 CE + 0.1 × im_end CE，再按题平均。首 token 与其他正文 token 等权。首批检查复用正式损失并记录两个 CE 和答案长度。

正式 V1 split18，1,864,963 参数，seed44/data42、读写头同为 3e-4、batch2/累积16、修正累积归一化、五轮，保存 epoch3/4/5。固定 epoch5 串行评估 PathVQA Validation，主结果使用原短答指令，补充结果移除指令，分别对比同 seed 同协议的 58.8752% 和 60.5688%。保持 raw、32 token、temperature 0。无 Test、无自动关机。训练和评估由用户启动。

## 2026-12-15 阶段一完成

`pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629` 已完成训练及两次 epoch5 Validation。带指令 59.9936%，无指令 60.9203%。详见两份实验台账。

## 2026-12-15 阶段二 B1，PathVQA seed44 读写头解耦，待用户启动

`pathvqa_v1_b1_answer90_stop10_read3e4_write1e4_5ep_seed44`，命令 `bash run_stage2_b1_pathvqa.sh`，输出 `pathvqa/outputs/阶段二/B1/<实验名>_<时间>_<PID>/`。只将阶段一 prefix_output 的 weight 和 bias 基础 LR 从 3e-4 调为 1e-4，三路 value_blocks 仍为 3e-4。沿用 split18、逐题 90/10 监督、model44/data42、batch2 累积16、修正归一化、从头训练五轮，保存第3/4/5轮。固定 epoch5 依次评估带短答指令与去指令的 Validation，对照阶段一 59.9936% 和 60.9203%。只跑 B1，无 Test、无自动关机。

## 2026-12-15 阶段二 B1 完成，PathVQA 读 3e-4 写 1e-4，seed44

`pathvqa_v1_b1_answer90_stop10_read3e4_write1e4_5ep_seed44_20261215_164754_14635` 已完成训练和两次 Validation。B1 两种协议均下降，参见两份实验台账。

## 2026-12-15 阶段二 B2，单次夜间 PathVQA seed44 读 1e-4 写 3e-4

`pathvqa_v1_b2_answer90_stop10_read1e4_write3e4_5ep_seed44`，运行 `bash run_stage2_b2_pathvqa.sh --shutdown`。仅对本次启动启用退出关机。对照阶段一，仅三路 value_blocks 基础 LR 从 3e-4 降至 1e-4，prefix_output 保持 3e-4。原始 V1 split18、逐题 90/10、seed44/data42、batch2 累积16，修正归一化，从头训练五轮保存 3/4/5。固定 epoch5 依次跑带短答指令和去指令的完整 Validation，对照阶段一 59.9936% 与 60.9203%。输出 `pathvqa/outputs/阶段二/B2/<实验名>_<时间>_<PID>/`。成功或执行报错均记录阶段及退出码并 sync，再用 Bash 调用 /usr/bin/shutdown。仅此一组，无重试、Test 或后续任务。

## 2026-12-16 阶段二 B2 完成，PathVQA 读 1e-4 写 3e-4，seed44

`pathvqa_v1_b2_answer90_stop10_read1e4_write3e4_5ep_seed44_20261215_211410_22117` 训练、两次 Validation 和关机请求均已正常退出。B2 相比阶段一两项均下降，结果与诊断已记入两份台账。

## 2026-12-16 阶段一 C1 待运行，PathVQA Q/K 归一化与逐层可学习缩放

`pathvqa_v1_c1_cosine_qk_answer90_stop10_lr3e4_5ep_seed44`，命令 `bash run_stage1_c1_pathvqa.sh`，输出 `pathvqa/outputs/阶段一/C1/<实验名>_<时间>_<PID>/`。对照为阶段一的 90/10 逐题监督、读写头均 3e-4，保留 split18、model44/data42、batch2 累积16 和修正的损失归一化。从头训练 5 轮，保存第 3/4/5 轮，固定第 5 轮跑带短答指令和去指令两次 Validation，分别对比 59.9936% 和 60.9203%。无 Test、无自动关机。

仅改变第 5/11/17 层的空间打分。投影后 Q 和每个 patch 的 K 分别用 FP32 做 L2 归一化（eps=1e-6），余弦相似度乘逐层独立的 exp(log_scale)，初值 √128，上限 100。新增三个 log_scale 使用单独的 AdamW 参数组，基础 LR 1e-3、零权重衰减，沿用原调度。总可训练参数 1,864,966。记录各层归一化前 Q/K 范数、缩放值、缩放参数梯度、patch 归一化熵与合并后最大概率。该组一起检验归一化和可学习缩放的联合效果。

## 2026-12-17 阶段一 C1 完成，PathVQA Q/K 归一化与逐层可学习缩放

`pathvqa_v1_c1_cosine_qk_answer90_stop10_lr3e4_5ep_seed44_20261217_100333_1415` 已完成训练及两次 Validation，详见实验台账。保留阶段一原始点积对照，后续候选顺序为 D1 共享96+私有32、D2 V1 跨层残差、D3 共享主干160+私有低秩残差 Rank16，均待实施。

## 2026-12-17 阶段一 D1 → D2 → D3 单次串行

用户授权 `bash run_stage1_d_pathvqa.sh --shutdown`。输出 `pathvqa/outputs/阶段一/D/<时间>_<PID>/{d1,d2,d3}`。三组分别从 V1 初始化审计后独立训练，固定 model44/data42、原始点积、三套 LN、90/10 监督、读写和新增模块 LR 3e-4、batch2 累积16、五轮保存3/4/5，固定 epoch5 带短答指令和去指令两次 Validation，不跑 Test。参考阶段一 59.9936% / 60.9203%。

- D1 共享96、私有32，分路 ReLU 后共享加权求和、私有加权拼接，1,864,963 参数。
- D2 原 V1 在 ReLU 后增加 192→32→192 GELU 残差，末层零初始化，1,877,475 参数。
- D3 共享160，加各层独立的 Rank16 线性残差，上投影零初始化，ReLU 后门控求和，1,831,683 参数。

D1 完成默认继续。用户通知后结合结果决定是否提前停止。套件目录 STOP 文件在各阶段启动前及训练每20步检查。全套成功后保存状态并关机，报错或中止则停止队列并保留现场。

## 2026-12-18 PathVQA D1、D2、D3 写入头串行实验完成

套件 `D/20261217_162406_11245` 三次训练与六次 Validation 均完成，未早停，关机命令返回 0。完整对比见实验台账。

## 2026-12-18 待运行 PathVQA 共享 Value 诊断

`bash run_pathvqa_value_audit.sh`，用户启动，固定阶段一 V1、C1、D1、D2 的 seed44/data42 第五轮检查点，按此顺序使用带短答指令的完整 Validation（6259 题，832 图）。每题仅在三路 Value 的 LN 输入处干预，正常 z、全局 g、纯增量 z−g、增强 2z−g，raw 贪心最多 32 tokens。统计三路增量范数比、去均值前后跨层和同图异问余弦、P20 偏移与逐题准确率。同图异问按问题对计权，零向量余弦缺失。输出 `pathvqa/outputs/阶段一/value_audit_seed44_epoch5/`，按完整图像断点续跑，冻结权重，不训练、不跑 Test、不自动关机。

## 2026-12-18 PathVQA 共享 Value 诊断完成

`value_audit_seed44_epoch5` 四组冻结权重的 16 个评估条件全部完成。配对统计与 V1 归档差异见实验台账。暂无新训练。

## 2026-12-18 F1/F2 同图异问快筛，待用户启动

`bash run_pathvqa_question_audit.sh` 使用阶段一 V1 seed44/data42 epoch5，短答指令 PathVQA Validation，raw 贪心 32 tokens。随机种子 42 从有不同问题的图片中抽 96 张，保留图内全部题，每题随机配同图另一不同文本，三组交换共用该配对。F1 保存三层合并前后空间概率，比较文本摘要、Query、中心化 logits、地图、读取摘要和写入偏移。F2 保持原问题输入，分别交换三个 Query、层门控和两者，与当次正常预测配对。按题计权，按图片聚类 bootstrap 5000 次，题型分组仅探索。输出 `pathvqa/outputs/阶段一/question_audit_v1_seed44_epoch5_96/`，按图续跑。不训练、不跑 Test、不自动关机。

## 2026-12-18 PathVQA F1/F2 同图换问快筛完成

用户已完成 F1/F2 四组。详见实验台账，未安排新训练。

## 2026-12-18 四种 Value 诊断，待用户启动

`bash run_pathvqa_value_sources.sh`。冻结阶段一 V1 seed44/data42 epoch5，复用 F1 的 PathVQA Validation 96 图、673 对定向换问和原始概率图。每图一次视觉前向，保留 Visual18，首题重算三层合并概率校验。最终 merger、各层 DeepStack 使用格子概率，原始及去均值 Patch 使用细粒度概率。输出位置平均余弦、中心化参与率有效秩、摘要余弦、差范数及相对变化、差范数除以空间 RMS 向量长度、相对同 L2 范数各向同性零和权重差的 RMS 增益。原始 Patch 另测格内均分权重后的差向量改变量，除以原差范数，允许大于 1。验证中心化不改变差向量。几何量按图、换问量按题汇总中位数。输出 `pathvqa/outputs/阶段一/value_sources_v1_seed44_epoch5_96/`，按图续跑，无生成、训练、Test 或关机。

## 2026-12-18 PathVQA 四种 Value 冻结诊断完成

`value_sources_v1_seed44_epoch5_96` 已完成，逐图复算见实验台账。暂未安排新训练。

## 2026-12-18 Patch 归一化与低秩诊断，待用户启动

`bash run_pathvqa_patch_norm.sh`。冻结阶段一 V1 seed44/data42 epoch5，复用 F1 Validation 96 图、673 对和三层细粒度概率。每图一次视觉前向，CPU float64 分析。比较 5/11/17 原始 Patch、逐位置无仿射 LayerNorm、L2、无仿射 RMSNorm、每图去空间中心化 PC1 并保留均值。LN/RMS eps=1e-6。记录范数、中心化参与率秩、前 1/2/5/10 主成分累计能量及固定地图换问指标。原始特征另测最高范数单点、最高 1% 和等量随机位置剔除，最高方差单通道和前 1% 通道剔除，PC1 能量与换问差能量、跨图轴对齐。输出 `pathvqa/outputs/阶段一/patch_norm_v1_seed44_epoch5_96/`，按图续跑，无训练、答案生成、Test 或关机。

## 2026-12-18 PathVQA Patch 归一化诊断完成

`patch_norm_v1_seed44_epoch5_96` 已完成，诊断结果见实验台账。暂未安排新训练。

## 2026-12-18 E0-A → E0-B → E4-B 单次串行训练与自动关机

用户明确授权本批次 GPU 训练、评估和自动关机。`bash run_stage1_e_pathvqa.sh --shutdown`，输出 `pathvqa/outputs/阶段一/E/<时间戳_PID>/{e0a,e0b,e4b}`。PathVQA seed44/data42，阶段一答案 90/10，读写 LR 3e-4，batch2 累积16，五轮留 3/4/5，固定 epoch5 完整 Validation 含短答指令及无指令，贪心 raw 32 tokens。E0-A 对 V1、E0-B 对 D2 仅增加最终 Value 逐位置无仿射 LN (eps=1e-6)。E4-B 对 E0-A 切换至各层原始 Patch 逐位置无仿射 LN、合并前概率、1024 维摘要 LN 与 64 维投影。参数依次 1864963、1877475、1560835。完成或失败记录退出状态并关机，手动 STOP 保留机器。未安排 Test。

## 2026-12-19 PathVQA E0-A、E0-B、E4-B 串行完成

三组训练与六项完整验证已结束，自动关机命令返回 0。产物在 `pathvqa/outputs/阶段一/E/20261218_152917_11376/`，结果见台账。无新增安排。

## E4-B 同图换问诊断

单次授权 `bash run_pathvqa_question_audit.sh e4b`，复用 V1 的 96 图、673 对短答 Validation，E4-B seed44/data42 epoch5，正常、只换 Query、只换 Gate、全换。冻结权重，无训练或关机。

## PathVQA E4-B F1/F2 配对复测完成

E4-B F1/F2 四组已完成，退出码 0，本次 GPU 授权结束。

## Question Encoder 梯度分解

用户单次授权 `bash run_pathvqa_question_grad.sh`。阶段一 V1/D2/E4-B seed44/data42，epoch 3/4/5，固定训练集256图各一题，8组各32题（判断14、what 12、where 4、其他2）。eval 模式按训练答案90/10损失逐题反传，Gate/Q5/Q11/Q17 路径对 u 及编码器参数的贡献与总梯度闭合检验，参数梯度另作32题平均。无参数更新、无关机。

## Question Encoder 梯度分解首次运行失败

首轮已停，关闭 TF32 后沿用原阈值与采样。

## Question Encoder 梯度分解精度修正后完成

同一批 256 图九检查点已完成，结果与失败记录均保留。单次重跑授权结束。

## W3 冻结分组写入，待用户启动

`bash run_pathvqa_w3.sh`，阶段一 V1 seed44/data42 epoch5，PathVQA 短答指令 Validation，贪心 raw 32 tokens。共享偏移加 6/8/6 组的零均值层分量残差，λ=0、0.25、0.5、1，主对照 0.5 对当次原模型 0，其余探索。优先复用 96 图 673 对 F1/F2 交换诊断，随后补齐 832 图 6259 题正常条件。FP32 偏移的未中心化参与率秩、位置间余弦、残差能量占比；按图片聚类配对 bootstrap 5000 次。输出 `pathvqa/outputs/阶段一/w3_v1_seed44_epoch5/`。按图断点续跑，不训练、不跑 Test、不关机。

## 2026-12-21 W3 首阶段快筛完成

96图快筛已完成，全量验证继续运行。

## 2026-12-21 W3 完整验证完成

全量验证完成，未启动新实验。

## W3 → G1 → G2 独立重训，2026-12-22 全部完成，关机命令返回 0

`bash run_stage1_wg_pathvqa.sh --shutdown`。各组独立从阶段一 V1 初始化训练，PathVQA seed44/data42、90/10 答案监督、读写 LR 3e-4、batch2 累积16、5轮保存3/4/5，第五轮带短答指令和无指令完整 Validation，贪心 raw 32 tokens。W3 在共享偏移上加 6/8/6 组零均值残差 λ=0.5，G1 仅将门控回传问题摘要的梯度乘0.25，G2 独立 Gate 池化权重从原池化复制（+128）。输出 `pathvqa/outputs/阶段一/WG/<时间戳_PID>/{w3,g1,g2}/`。正常结束或出错写状态后关机，手动 STOP 保留机器。无 Test。

## W3 重训权重残差消融，2026-12-22 十组验证全部完成

bash run_w3_retrained_sweep.sh。固定 WG/20261221_115122_7160/w3 seed44 epoch5，按 0.5、0、0.25、0.75、1 串行执行短答和无指令 PathVQA Validation，各6259题，raw greedy 32。以同次0.5为基准，主比较0对0.5，记录0.5与原归档的预测差异。输出 pathvqa/outputs/阶段一/W3_retrained_sweep/。仅推理，保留机器。

## W3 写入反向传播诊断，2026-12-22 已完成 256/256
单次授权，固定 WG W3 epoch5 seed44，沿用 256 个训练样本，交叉前向与局部写入雅可比系数 0 和 0.5。仅分析，零优化步。

## W3-F 单组重训，2026-12-22 已完成
bash run_stage1_wg_pathvqa.sh --w3f-only。PathVQA seed44/data42，保持阶段一 W3 初始化、6/8/6 分组及 λ=0.5，仅分组残差 detach。90/10 监督，读写 LR 3e-4，batch2 累积16，保存 epoch 3/4/5，epoch5 带短答和无指令完整 Validation，对照 W3 与 V1。输出 pathvqa/outputs/阶段一/WG/<时间戳_PID>/w3f/。保留机器。

## 返修第一批，2026-12-23 前三组完成，W3 seed46 训练中（20261223_111249_3868）
bash run_stage1_wg_pathvqa.sh --revision-batch1 --shutdown。PathVQA，按 V1-90 seed45、W3-90 seed45、V1-90 seed46、W3-90 seed46、W3 原始 token 均值监督 seed44 串行，data42，读写3e-4，batch2累积16，保存3/4/5轮，每组epoch5带短答及无指令 Validation，raw greedy 32。输出 pathvqa/outputs/阶段一/WG/<时间戳_PID>/。正常完成或报错写状态后关机，STOP 保留机器。

## 2026-12-23 晚调整，W3 seed44 三项消融
取消上一批第五组原始监督及自动关机。bash run_w3_ablation_seed44.sh 等待旧批次释放 WG 锁，核验 W3-90 seed46 单组成功及两份 6259 题验证摘要。串行 C-qmap（共享 Query）、C-gate（共享层 logits）、Image-only（两者共享并移除提示分支问题编码器）。固定 PathVQA seed44/data42，W3 6/8/6 λ=0.5，90/10，读写 3e-4，batch2 累积16，保存 3/4/5 轮，仅第 5 轮短答 Validation raw greedy 32。与相同协议 W3 seed44 配对。输出 pathvqa/outputs/阶段一/WG/after_20261223_111249_3868_seed44/。失败即停，全程保留开机。

## 2026-12-24 09:19 三组短答已完成，接续无指令推理
复用 after_20261223_111249_3868_seed44 下 c_qmap、c_gate、c_image_only 的 epoch_5，依次执行 PathVQA Validation --no-instruction，raw greedy32，输出各组 eval_validation_no_instruction/epoch_5。no_instruction_queue 记录进度，失败即停，保留开机。

2026-12-24 09:56:06 无指令三组全部完成，exit_code=0，保留开机。

## 2026-12-24 W3 词级读取 seed44
bash run_w3_token_reading_seed44.sh 串行 A1（每词独立空间 softmax 后按原文本权重融合）和 A2（每层以温度1的 log-mean-exp 匹配度修正词权重，三个可学习系数初值1）。Gate 使用原文本摘要，W3 6/8/6 λ=0.5。PathVQA seed44/data42，90/10，读写3e-4，batch2累积16，训练5轮，保存3/4/5，仅第5轮无额外指令 Validation raw greedy32。输出 pathvqa/outputs/阶段一/WG/token_reading_<时间戳_PID>/{a1,a2}/。失败即停，保持开机。

2026-12-24 13:35:27 A1 完成，A2 已串行启动，目录 token_reading_20261224_103011_45330。

2026-12-24 16:38:31 A2 和串行队列均成功结束，保留开机。

## 2026-12-24 W3 空间读取 E → D
bash run_w3_token_reading_seed44.sh --spatial-ed。E 每层共享参考 Query 克隆原查询头偏置，通用摘要经原 LN，问题摘要减通用摘要经无仿射 LN，系数0.25，共用 Value 投影，新增384参数。D 独立从 W3 初始配置重训，原点积加 32 维 tanh 图文匹配标量，新增24768参数。两组均 PathVQA seed44/data42，W3 6/8/6 λ=0.5，90/10，读写3e-4，batch2累积16，保存3/4/5，仅第5轮无指令 Validation raw greedy32。pathvqa/outputs/阶段一/WG/spatial_reading_<时间戳_PID>/{e,d}/。E 验证成功直接启动 D，用户决定是否提前停止 D，结束保留开机。

2026-12-24 19:52:27 E 完成，D 已接续，目录 spatial_reading_20261224_164852_55778。

## 2026-12-24 D 后接 W3、A1 地图快筛
bash run_map_screen_after_d.sh 等待 55778 释放锁并检查 D 和原队列成功退出。依次 W3、A1 seed44 第5轮，PathVQA Validation 复用 F1/F2 seed42 的96图673对，空指令 raw greedy32。M0 原始，M1 循环 11/17/5，M2 三路复制17，M3 三层等权平均，M4 同图同排列打乱三层，M5 同图配对问题地图。合并后替换，原 Gate 不变。输出 pathvqa/outputs/阶段一/WG/map_screen_after_55778/{w3,a1}/。仅冻结诊断，失败即停，保持开机。

2026-12-24 D 22:55:22 完成，map_screen_after_55778 两模型六组 23:12:54 完成，均退出0，保留开机。

## 2026-12-24 夜间四组 A1 训练
bash run_a1_overnight_four.sh 一次串行 SLAKE English A1 seed44、SLAKE English W3 C-qmap seed44、PathVQA A1 seed45、PathVQA A1 single17 seed44。前两组英文训练4918题（原清单4919题，qid 1622 空答案由既有加载器跳过），验证1053题，英文训练/验证图像 SHA256 无交叉。最后一组保留原第17层读头，单摘要送入原三个投影和 Gate，1,565,699 参数（Key 无偏置）。统一 data42、W3 6/8/6 λ=0.5、90/10、读写3e-4、batch2累积16、5轮保存3/4/5，仅epoch5无额外指令 Validation raw greedy32。输出 pathvqa/outputs/阶段一/WG/overnight_<时间戳_PID>/，失败即停，保留开机。

2026-12-25 07:44:33 overnight_20261224_233436_411114 四组均成功结束，保持开机。
2026-12-25 W3 PathVQA 串行单次授权，单层17 seed44 → C-qmap seed45 → seed46。90/10，5轮，仅无指令 Validation，保持开机。
2026-12-25 晚间待跑（未启动，待单次授权）PathVQA W3 Image-only seed45、46，沿用 90/10、5 epoch、无额外指令 Validation，配对比较完整 W3。

2026-12-25 11:10 调整，单层17验证完整结束后 STOP 拦截 C-qmap 45/46，Image-only 45/46 延期。单次授权 run_w3_screen.sh 自动接续，目录 pathvqa/outputs/阶段一/WG/s2_s1_s5_after_427819，失败即停，禁止关机。S2 W3 epoch5 seed44–46 全量无指令 Validation 教师强制首token排名、分差、熵与正文平均NLL，按三次答对次数汇总。S1 seed44 epoch4/5均值、3/4/5均值、3/4/5按1:2:3加权，仅无指令 Validation。S5 W3 seed44 epoch5 Train 打乱seed42，YN、What频次≥6和≤5、Where、其他各8批16题，90/10梯度余弦，冻结参数不更新。
2026-12-25 单层17于12:34:23完成，两组C-qmap已拦截，12:34:24自动接续S2-44。
2026-12-25 S2/S1/S5 于13:43:36完成，GQA-10K 数据12:42:47 READY。
2026-12-25 M1 已有 PathVQA Validation raw 全量审计，按指令分开，辅助冠词EM、空格词袋F1、前后缀、长度及重叠；无指令配对区间。M2 W3/C-qmap/Image-only/Single17 seed44 epoch5 无提示词6259题逐token教师强制，配对NLL、首次分歧与生成停止概率。单次授权，串行完成后保持开机。
M1 于14:18:52完成。M2 同时开始，WG/m1_m2_seed44_20261225_141845_445920。
M2 四组完成 2026-12-25 14:58:28，exit 0，保持开机。
2026-12-25 W3 S4-B → A，run_w3_s4.sh，PathVQA seed44/data42，读写3e-4，5轮独立初始化，90/10。B 仅开放题首位hinge margin=1 lambda=0.1按批内所有题平均；A 正文首位2倍按N+1归一。只做epoch5无指令验证，完成保持开机。
S4-B 18:20:36成功，A已接续，19:31训练42%。
2026-12-25 21:21:36 S4-B→A队列完成 exit 0，保持开机，无后续任务。
2026-12-25 run_cross6.sh 串行探索，GQA-10K Base → EndoVis-18-VQLA Base → EndoVis W3 → EndoVis W3 C-qmap → GQA W3 → GQA W3 C-qmap。seed44/data42，90/10，读写3e-4，batch2累积16修正，5轮存3/4/5，仅验证末轮。统一长边上限640，原问题贪心32，短答案忽略大小写、空格差异及句尾英文句点，EndoVis 连字符和下划线换空格，另报去器官题结果。完成保持开机。
2026-12-25 21:41:27 +08:00 已启动 pathvqa/outputs/阶段一/WG/cross6_20261225_214127_459912，6100971，PID 459912，shutdown=0。两套训练与验证图片路径无交集，CPU样本组批通过。
cross6 gqa_base 22:21:07 exit 0，EndoVis Base 22:42:37 已完成2404/2769。
cross6 endovis_base 2026-12-25 22:46:01 exit 0，endovis_w3 23:08 训练进度436/1410。
2026-12-26 00:05:19 endovis_w3 exit 0。00:55:22 endovis_c_qmap 954/1410，后续GQA W3、C-qmap。
2026-12-26 cross6 全六组 exit 0。EndoVis C-qmap 01:25:12，GQA W3 02:30:50，GQA C-qmap 03:35:42 完成，保持开机。
2026-12-26 run_w3_read.sh，单次串行R1 → R2，W3 C-qmap 为参照，PathVQA seed44/data42，90/10，5轮存3/4/5，batch2累积16修正，读写和新读取分支3e-4，epoch5无额外指令 Validation greedy32，保持开机。R1 逐层64通道 1+0.5*tanh，门投影初始零。R2 逐层秩32动态投影，tanh门，无偏置，升维初始零。筛选标准3868/6259，较基线至少+1pp。
2026-12-26 12:09:15 +08:00 已启动 pathvqa/outputs/阶段一/WG/w3_read_20261226_120915_483577，aac0188，PID 483577，shutdown=0。5项CPU测试通过，R1真批梯度与生成回读通过，新分支梯度范数0.005005。
2026-12-26 15:09:44 R1完成 exit 0，17:20:07 R2训练2368/3075。
2026-12-26 run_pathvqa_pc1.sh 排在 w3_read_20261226_120915_483577 成功结束后。冻结 PathVQA C-qmap、R1、R2 各seed44 epoch5，分别用6259条验证问题（不含标签）拟合中心和PC1，同一固定96图673题重跑原摘要、均值+PC1、去PC1保留均值、均值。原问题无指令 greedy32，按图配对bootstrap，探索性诊断，保持开机。
2026-12-26 17:54:11 已挂起等待 R2，PID493087，fd315d0，pathvqa/outputs/阶段一/WG/pc1_after_483577，shutdown=0；仅在原队列及R2 exit_code=0后串行 c_qmap/r1/r2。CPU模拟测试及前两个模型数据核对通过。
2026-12-26 R2 于18:11:38完成，三模型PC1干预18:25:35完成，均exit 0，保持开机。
2026-12-26 SLAKE English C-qmap seed44 epoch5诊断，冻结同一模型，1053题无指令 greedy32。S0复测，S1固定4918题训练摘要均值，S2固定同训练集门控概率均值，S3三层均分。串行，保持开机。
2026-12-26 19:23:26 slgate_726cad0 S0–S3 已全部完成，SUITE_DONE，保持开机。
2026-12-26 R3-A → R3-B 单次串行，bash run_w3_read.sh r3，PathVQA seed44/data42，5轮90/10，读写及新增分支3e-4，epoch5无指令Validation greedy32，保持开机。C-qmap + W3上新增三层各自32维patch逐词交互，A逐通道，B动态32×32矩阵，零初始化上投影。
2026-12-26 19:50:23 +08 启动 9f08a49，PID497190，pathvqa/outputs/阶段一/WG/w3_read_20261226_195023_497190，日志同级 r3_9f08a49.log；order=r3a,r3b，shutdown=0。
2026-12-26 22:54:34 R3-A成功，R3-B已自动启动，23:19进度432/3075，保持开机。
2026-12-26 R3-B已停。23:33:31 启动单次 PathVQA base_no_instruction_20261226_2333 验证，PID504387。复用实验七 LoRA r2/r8、CoCoOp 的seed44无指令预测对照。
2026-12-27 00:39:14 PathVQA无指令Base验证完成，6259题，长答格式限制已记录，CPU统计完成。
2026-12-27 单次授权 gate4，PathVQA W3 C-qmap 45/46 → Image-only 45/46，90/10，5轮，epoch5仅无指令Validation，保持开机。结束后CPU三种子同图配对。另CPU只读分析GQA-10K W3与C-qmap。
2026-12-27 00:59:57 gate4 已启动，PID507870，commit 56540a9，shutdown=0。pathvqa/outputs/阶段一/WG/w3_controls_20261227_005957_507870/，总日志同级 gate4_56540a9.log；结束时自动写 paired_gate4.json。五份已有预测协议与配对检查通过。GQA CPU 分析已完成。
2026-12-27 11:40 gate4 前三组验证成功，Image-only seed46训练1752/3075，等待验证及自动汇总。
2026-12-27 单次授权：gate4完成后 PathVQA W3 C-gate seed45→46，空间Query动态、层权重共享，data42，5轮90/10读写3e-4，epoch5无指令Validation，保持开机。最后CPU按图配对汇总四种配置三种子及交互项。
2026-12-27 11:45:24 +08 已挂起 PID525692，6dc4766，pathvqa/outputs/阶段一/WG/w3_controls_20261227_114524_525692/，日志同级 cgate_6dc4766.log。核对共享锁等待507870，gate4及Image-only46成功且汇总存在后串行45、46，paired_factorial.json，shutdown=0。
2026-12-27 13:05:15 gate4及paired_gate4.json成功完成；13:13核对C-gate45已接续训练，随后46，保持开机。
2026-12-27 16:07:51 C-gate45结束，16:42核对46正常训练613/3075，待三种子交互汇总。
2026-12-27 19:11:45 C-gate46及三种子析因汇总全部完成，exit 0，paired_factorial.json复核通过，保持开机。

2026-12-27 单次授权 1→2→6，bash run_w3_controls.sh visual6，PathVQA W3。三层独立 v18_private seed44→45→46，接 c_no_visual seed44→45→46。data42，90/10，读写3e-4，5轮存3/4/5，batch2修正累积16，epoch5仅无指令 Validation greedy32 raw。地图固定5/11/17。独立版17沿用同seed原始参数，5、11层各增加独立S8与Av10，独立CPU生成器seed+51117初始化，标准差0.02，学习率3e-5/1e-4。总参数1,901,827/1,846,531。第一组出分后默认续跑，仅用户决定跳过第2项时在本轮目录建立SKIP_2，训练中于下一优化步退出可选组，验证中等本次验证结束；异常即停，全程保持开机。共享和L系列未列入本次队列。
2026-12-27 19:41:18 +08 已启动，PID 538745，08adf89（GitHub推送成功，服务器直连失败后以同提交Git增量包校验快进），shutdown=0。目录 pathvqa/outputs/阶段一/WG/w3_controls_20261227_194118_538745，总日志同级 visual6_08adf89.log。独立版seed44真实批次各层两组提示梯度均非零，生成重载通过，训练中。
2026-12-27 22:56:05 三层独立Visual18 seed44完成，exit 0。23:21:44核对seed45已自动接续，432/3075。
2026-12-27 23:23:27 按用户指令 SKIP_2 生效，独立三层45在460/3075步停止，46未启动。第6项 c_no_visual 44→45→46 接续，23:23:46 核实44已完成2步，首批确认视觉提示参数已删除、注入旁路，1,846,531参数，shutdown=0。

2026-12-27 新增单次授权 W3 17/17/17 seed44。bash run_w3_triple17.sh w3_controls_20261227_194118_538745 等待同一WG锁及删除Visual18三组全部成功。PathVQA data42，基于原版W3只将三个独立读取头的来源由5/11/17改为17/17/17。Visual18仅17层，原始三路投影、动态门控、共享最终Value及W3分组写入均保留，1,864,963参数。90/10，读写3e-4，5轮存3/4/5，batch2修正累积16，epoch5仅无指令Validation greedy32 raw。保持开机。
2026-12-27 23:31:14 +08 接续进程 PID545560 已挂起，提交 d8631cb，状态 waiting_for_visual6，核实与 PID538745 使用同一锁，shutdown=0。目录 pathvqa/outputs/阶段一/WG/triple17_after_w3_controls_20261227_194118_538745，总日志同级 triple17_d8631cb.log。此时 c_no_visual 44 已训练146/3075步。
2026-12-28 08:02:49 删除Visual18三组及visual6队列成功结束。17/17/17 seed44自动接续，09:28:34 已训练1570/3075步，首批三套Q/K梯度均非零，可训练参数1,864,963，shutdown=0。
2026-12-28 11:01:56 +08 W3 17/17/17 seed44 已完成，exit 0，Validation 61.0481%，CPU配对已完成，当前授权队列结束，保持开机。

2026-12-28 新批次单次授权，bash run_w3_controls.sh layers3 串行 PathVQA W3 L3-A 7/15/23 → L2-B 11/11/11 → L2-C 5/5/5。固定seed44/data42，Visual18仅17层，三个独立Q/K头、共享最终Value、三路投影、动态Gate与W3写入保持一致，1,864,963参数。90/10，读写3e-4，batch2修正累积16，5轮存3/4/5，仅epoch5无指令Validation greedy32 raw，失败即停，保持开机。本批不排9/13/17、两层对照或seed45/46。
2026-12-28 11:19:29 +08 已启动，473d60f，PID564587，shutdown=0，目录 pathvqa/outputs/阶段一/WG/w3_controls_20261228_111929_564587，总日志同级 layers3_473d60f.log。首项训练真实批次诊断包含map7/15/23，三个独立Q/K头及Visual18两组参数梯度均非零。
2026-12-28 14:21:33 +08 7/15/23完成，exit 0，60.1054%，CPU配对已完成。14:43:49 核对11/11/11已接续至406/3075步，首批三套Q/K梯度非零。5/5/5待接续，保持开机。
2026-12-28 16:37 +08 返修后续顺序见 [QDPT 返修训练计划](QDPT返修训练计划.md)。当前 11/11/11 → 5/5/5 维持原队列，后续先比较独立短训练预算和验证集超参数，再补种子及主表。新增项仅为计划。
2026-12-28 16:54 +08 [04 评估规则](QDPT返修训练计划.md#04-已确定的评估规则)已确定。T/H 初筛看末轮，正式对比在最后最多三轮中按验证集选轮。独立留出集单列为 16a，在 17 跨数据集选参前讨论。L2-B 11/11/11 训练至 2806/3075 步，L2-C 5/5/5 排队，T 系列仍为计划。
2026-12-28 17:03 +08 调整顺序，L2-B 训练及验证完成后暂缓 L2-C 5/5/5，接续单次授权的 T2-A → T2-B → T3-A → T3-B。17:02:58 已挂拦截进程 573992，等待 L2-B 进入验证后给原队列写 STOP。bash run_w3_short.sh w3_controls_20261228_111929_564587 等待同一 WG 锁，核实 L2-B 成功且 5/5/5 未开始训练后接续。失败即停，保持开机。
四组各从冻结基座重新初始化 W3，PathVQA seed44/data42，90/10，读写 3e-4，batch2 修正累积16，原版 5/11/17，Visual18 仅第17层。T2/T3 分别为 1230/1845 步。A 全组线性预热 37/56 步后线性衰减。B 保持 P20 和视觉提示的标准曲线，问题编码、地图、门控、视觉投影和写入头预热 93 步，保持至 796/816 步后线性衰减至零。逐轮保存，当前只评各自末轮无额外指令 Validation greedy32 raw。
2026-12-28 17:09:18 +08 L2-B 进入验证，旧队列 STOP 已写入。4e50430 已推送并快进部署，本机和服务器均通过 CPU 调度曲线和队列测试。17:10:05 PID575481 挂入同一 WG 锁，shutdown=0，输出 pathvqa/outputs/阶段一/WG/short_after_w3_controls_20261228_111929_564587，日志同级 short_4e50430_after_564587.log。
2026-12-28 17:22:25 +08 L2-B 单项 exit 0，验证61.0641%，5/5/5 按计划拦截，未启动训练（原队列 stopped/130）。同秒 T2-A 自动开始，已核实 1230 步、全组预热37步、存第1和2轮。T2-B、T3-A、T3-B 依次等待，保持开机。
2026-12-28 18:36 +08 [返修训练计划](QDPT返修训练计划.md)调整 09–15。T 系列先选短训练方案，H5 在读写 3e-4 下补跑单路 128 维的短训练和五轮训练，复用 64 维对应结果。联合选宽度及日程后依次做 H1、H4、H2、H3，最后补齐 H5 的 32/64/128 维同协议对照，再验证组合。若短训练选 B，比较的是容量与整套训练方案的交互。仅调整后续计划，当前队列仍为 T2-A → T2-B → T3-A → T3-B。
2026-12-28 18:42:01 +08 T2-A 验证完成，58.9232%，exit 0。T2-B 自动接续，日志核实总步数1230，动态分支预热93步、保持至796步。后续 T3-A、T3-B 保持原排队顺序。
2026-12-28 20:02:17 +08 T2-B 验证成功，59.1149%，exit 0。T3-A 已接续，20:21:13 训练至344/1845步。T3-B 排队，保持开机。
2026-12-28 21:55:43 +08 T3-A 验证成功，59.5303%，exit 0。T3-B 已接续，22:07:07 训练至204/1845步，保持开机。
2026-12-28 22:15:37 +08 用户调整计划，T3-B 于360/1845步按指令提前停止，exit 130，保留日志。固定原版五轮线性日程，取消09a、09c。单次授权 bash run_w3_controls.sh h5 串行训练 PathVQA W3 单路128维 → 32维，均从头训练，复用原版64维五轮61.1599%。5/11/17、Visual18仅17层、P20分组6/8/6、seed44/data42、90/10、读写3e-4、batch2修正累积16，存3/4/5，末轮无指令Validation greedy32 raw，失败即停，保持开机。固定原始每路公共通道初值，新增维度用独立CPU随机流初始化。H5完成后选择H1的参照宽度。
2026-12-28 22:20:07 +08 H5 已启动，18dceea 已推送并快进部署，本地 11 项及服务器 H5 两项 CPU 测试通过。PID585348，shutdown=0，目录 pathvqa/outputs/阶段一/WG/w3_controls_20261228_222007_585348，总日志同级 h5_18dceea.log。128维首批实测2,848,003参数，三路投影和写入头梯度非零，读写学习率3e-4，正常进入3075步训练，32维排队。
2026-12-28 22:30 +08 本次仅追加第 3 组，bash run_w3_controls.sh h5_512 w3_controls_20261228_222007_585348。等 128 维和 32 维均成功后串行跑 512 维 5/11/17（拼接 1536 维，8,746,243 参数）。沿用 PathVQA W3 seed44/data42、五轮、90/10、读写 3e-4、batch2 修正累积16，保存 3/4/5，仅末轮无指令 Validation greedy32 raw，失败即停，保持开机。第 4 组 17/17/17 未安排。
2026-12-28 22:33:39 +08 512 维接续进程 PID586075 已挂起，等待与 PID585348 相同的 WG 锁。提交 8925bc5 已推送并预取，前两组仍使用 18dceea。成功后从已预取的分支快进至 8925bc5，启动单组 512 维，shutdown=0。接续日志 pathvqa/outputs/阶段一/WG/h5_512_8925bc5_after_585348.log。22:34 时 128 维训练至 251/3075 步。
2026-12-29 09:10 +08 H5 三组均完成，128维01:21:21得60.2812%，32维04:22:21得60.1853%，512维07:22:44得60.5848%。512维输出 WG/w3_controls_20261229_042221_586075/pathvqa_h5_512_seed44。64维原版61.1599%在本轮验证中最高。后续H1待定，未追加训练。
2026-12-29 09:17 +08 09e 已确定 W3 单路 64 维、拼接 192 维，1,864,963 参数。按本次指令启动 H1，bash run_w3_controls.sh h1 仅串行 1e-4 → 2e-4 → 5e-4，复用 WG/20261221_115122_7160/w3 的 3e-4 末轮 61.1599%。只同步改变 value_blocks 与 prefix_output 学习率，固定 PathVQA seed44/data42、5/11/17、Visual18 仅17层、90/10、batch2 修正累积16、5轮线性调度、保存3/4/5，仅末轮无指令 Validation greedy32 raw，按04选参，失败即停，保持开机。
2026-12-29 09:19 +08 H1 已启动，提交 e4c871e，PID 603110，队列 pathvqa/outputs/阶段一/WG/w3_controls_20261229_091900_603110，总日志 pathvqa/outputs/阶段一/WG/h1_e4c871e.log。09:20 核对 1e-4 组训练 20/3075 步，视觉投影、写入头峰值学习率均为 1e-4，三路投影与写入头均有梯度。2e-4、5e-4 已排队，完成后保持开机。
2026-12-29 M3 · PathVQA 开放题文本语义盲审预实验，按用户指令直接开展。复用 seed44 无指令 Validation，抽样 seed42，五模型同一批 300 题，GPT-6 Luna 双评、分歧第三评。只补充分析严格等价答案，原 EM、模型选择和 H1 队列保持不变。记录目录 pathvqa_semantic_audit_300/。
2026-12-29 M3 300题盲审及分歧复核已完成，报告 pathvqa_semantic_audit_300/report.md，仍用原 EM 选参。
2026-12-29 20:14 +08 H1 完成，按04保留3e-4，14直接复用09e。按本次单次授权 bash run_w3_controls.sh h4_h2 串行四组 H4 问题摘要64 → 256 → H2 文本P10 → P30。每组独立从同一冻结基座初始化，仅改变一项。H4 查询输入及门控随摘要变化，空间Q/K固定128；H2 问题摘要128，按3/4/3和9/12/9分组，组内匹配P20初始化，λ=0.5。固定W3 PathVQA seed44/data42、5/11/17、Visual18仅17层、每路投影64、读写3e-4、监督90/10、batch2修正累积16、五轮线性预热3%、保存3/4/5，仅末轮无指令Validation greedy32 raw，失败即停，保持开机。
2026-12-29 20:15:43 +08 H4 → H2 已启动，提交 c0f0eba，PID 621108，shutdown=0。目录 pathvqa/outputs/阶段一/WG/w3_controls_20261229_201543_621108，总日志 pathvqa/outputs/阶段一/WG/h4_h2_c0f0eba.log。本地和服务器各13项 CPU 测试通过，H4 64维首批审计1,663,555参数，七组梯度均非零，前缀20，原始输入嵌入保持一致，读写学习率均为3e-4。
2026-12-30 09:14 +08 H4/H2 首轮完成，按04保留问题摘要128维，P30 61.4635% 暂列第一。单次授权 bash run_w3_controls.sh h2_long 串行 P40（12/16/12，1,916,163参数）→ P50（15/20/15，1,941,763参数），按3/4/3递增并保持组内共有位置初始化一致。每组从冻结基座独立训练，W3 PathVQA seed44/data42，问题摘要及空间Q/K 128、5/11/17、单路64维、Visual18仅17层、λ=0.5、读写3e-4、90/10、batch2修正累积16、五轮线性预热3%、存3/4/5，仅末轮无指令Validation greedy32 raw，失败即停，保持开机。
2026-12-30 09:17:33 +08 H2 P40 → P50 已启动，PID 642498，shutdown=0，目录 pathvqa/outputs/阶段一/WG/w3_controls_20261230_091733_642498，总日志 pathvqa/outputs/阶段一/WG/h2_long_ae1f943.log。提交 ae1f943 已推送，AutoDL 直连 GitHub 失败后经校验的单提交 Git bundle 快进同步，本地及服务器各14项 CPU 测试通过。P40 首批 1,916,163 参数，40个前缀位置，七组梯度非零，读写学习率均为 3e-4。
2026-12-30 18:21 +08 H2 扩展两组已完成，P30 五档最高（61.4635%）。按单次授权 bash run_w3_controls.sh h3 串行 Visual9（4+5，1,855,747参数）→ Visual36（16+20，1,883,395参数）。按第15项固定原始P20（6/8/6、λ=0.5）与Visual0、Visual18比较，视觉提示仅第17层、两组峰值学习率3e-5与1e-4。共有位置沿用Visual18初值，扩展位置以独立CPU随机数生成。W3 PathVQA seed44/data42，问题摘要及Q/K 128、5/11/17、单路投影64、读写3e-4、90/10、batch2修正累积16、五轮线性预热3%、独立初始化，存3/4/5，仅末轮无指令Validation greedy32 raw。异常即停，保持开机。
2026-12-30 18:23:37 +08 H3 Visual9 → Visual36 已启动，PID 657365，shutdown=0，目录 pathvqa/outputs/阶段一/WG/w3_controls_20261230_182337_657365，总日志 pathvqa/outputs/阶段一/WG/h3_fbbe80e.log。提交 fbbe80e 已推送，AutoDL 经校验的 Git bundle 快进同步，本地及服务器各17项 CPU 测试通过。Visual9 首批共1,855,747参数，两组为4096、5120，梯度均非零，学习率分别3e-5、1e-4，文本前缀20，读写均3e-4。
2026-12-31 00:34 +08 H3 完成，保留 Visual18。按单次授权执行 bash run_w3_controls.sh p30_confirm。PathVQA W3 P30（9/12/9，问题摘要128，Visual18，5/11/17，投影64，λ=0.5，90/10，读写3e-4，batch2修正累积16，data42）seed45 → 46 各自从头训练五轮存3/4/5并验证末轮 → P30 seed44/45/46 第3、4轮 → P20 seed44/45/46 第3、4轮 → LoRA-r2 seed44 第3、4轮。仅无指令Validation 6259题 raw greedy32，复用对应第5轮，逐方法逐种子选3/4/5最高分，同分取较早轮次。独立结果目录，异常即停，保持开机。主表权重复用仍需第16项协议核对。
2026-12-31 00:35:50 +08 p30_confirm 已启动，PID 668004，shutdown=0。提交13a5fb6已推送，服务器快进至同一提交。目录 pathvqa/outputs/阶段一/WG/w3_controls_20261231_003550_668004，总日志 pathvqa/outputs/阶段一/WG/p30_confirm_13a5fb6.log。两项本地模拟测试、服务器7项CPU测试和五套旧权重预检通过。P30 seed45 首批可训练参数 1,890,563，七组梯度均非零，实际进入训练。选轮结果各存于 select_p30、select_p20、select_lora_r2 下的 selection.json。

2026-12-31 09:10:30 +08 p30_confirm 前四组完成，均 exit 0。P30、P20 各三个种子全部选第5轮。select_lora_r2 已开始 seed44 第3轮验证，随后第4轮，保持开机。

2026-12-31 09:39:52 +08 p30_confirm 五组全部完成，exit 0，保持开机。第15a项完成，P20/P30 各三种子及 LoRA-r2 seed44 均选第5轮。

2026-12-31 09:43 +08 用户锁定 W3 P20 + Visual18，保留90/10，P30 初筛领先及跨种子复核回落均保留。单次授权 python -m diagnostics.run_pathvqa_cocoop_pair 串行 PathVQA CoCoOp-style h354（1,866,594）→ h160（873,120），P20，seed44/data42，原始监督，Prompt/Meta-Net 0.3/3e-4，batch2 修正累积16，五轮，按第3/4/5轮无指令 Validation raw greedy32 选最高分，同分取较早轮次。异常即停，保持开机。

2026-12-31 09:44:12 +08 CoCoOp h354 → h160 已启动，PID 686194，shutdown=0，提交 8b502b5 已推送并快进部署。队列目录 pathvqa/outputs/阶段一/WG/cocoop_pair_20261231_094412_686194，汇总日志 pathvqa/outputs/阶段一/WG/cocoop_pair_8b502b5.log。两项本地模拟测试及七项服务器 CPU 测试通过。h354 首批 1,866,594 参数，Prompt/Meta-Net 梯度范数 0.5050/0.8631，原始监督，数据种子42。

2026-12-31 16:13:53 +08 第15b项 CoCoOp h354 → h160 seed44 两组均完成，分别为60.4090%和60.1534%，均选第5轮。队列 cocoop_pair_20261231_094412_686194 正常结束，shutdown=0。复用于第18、20项 PathVQA seed44。
2026-12-31 17:32 +08 第19项 PathVQA，按本次授权 python -m diagnostics.run_pathvqa_cocoop_pair --extend-seeds，串行 CoCoOp h354 seed45 → 46 → LoRA-r2 seed45 → 46。复用各自 seed44 配置，原始监督，数据42，五轮修正累积，CoCoOp P20 0.3/3e-4 batch2×16，LoRA 全模型注意力 r2 alpha4 1e-4 batch1×32。只评第3/4/5轮无指令 Validation raw greedy32，按 Overall 最高选轮，同分取较早轮次。异常即停，保持开机。
2026-12-31 17:33:32 +08 第19项 PathVQA 补种子队列已启动，PID 699451，shutdown=0。提交 5d8ce6f 已推送并快进部署，本地 3 项、服务器 8 项 CPU 测试及全部 16 次命令参数预检通过。目录 pathvqa/outputs/阶段一/WG/baseline_seeds_20261231_173332_699451，日志 pathvqa/outputs/阶段一/WG/baseline_seeds_5d8ce6f.log。h354 seed45 首批 1,866,594 参数，Prompt 和 Meta-Net 梯度范数 0.4403、0.8978。
2026-12-31 19:59 +08 返修计划第16a项已定。PathVQA、SLAKE-English、GQA-10K 为三种子主表，SLAKE 仅用官方英文划分，第17项仅扫 SLAKE-English。第16b项另取 GQA 未使用图片并核验独立性，已有5000题验证集只作开发。第21项 RSVQA-LR 转为探索性补充，先跑 seed44，W3 直接用 3e-4，统一五轮、验证选轮、greedy32，核对可复用权重。遥感 seed45、46 移至末项37，有空再补。若未补齐，在回复中明确 R4 原三数据集多种子要求的完成范围。当前 PathVQA 运行队列不变。

2027-01-01 13:17:24 +08 第15c项 baseline_seeds_20261231_173332_699451 四组完成，stage=completed，shutdown=0。第19项 PathVQA 三种子主对照的训练与验证选轮已齐，CoCoOp h354 45/46 均选第5轮、LoRA-r2 45/46 分别选第5/4轮。最终 Test 仍待锁定后统一评估。
2027-01-01 13:20 +08 第17项，单次授权 python -m diagnostics.run_slake_en_w3_lr，串行 SLAKE-English W3 P20 seed44/data42，读写头同步 1e-4 → 2e-4 → 3e-4 → 5e-4。每组从头训练，英文4918题、90/10、Visual18、5/11/17、单路64、batch2修正累积16、线性预热3%、五轮存3/4/5。仅第5轮英文 Validation 1053题，英文短答模板、greedy32 raw，按正确数选率，同分优先原配置3e-4，其余同成本同分按队列顺序。异常即停，保持开机。
2027-01-01 13:23:12 +08 第17项 SLAKE-English W3 P20 seed44 四组已启动，PID 733119，shutdown=0，目录 pathvqa/outputs/阶段一/WG/slake_en_w3_lr_20270101_132312_733119，总日志 pathvqa/outputs/阶段一/WG/slake_en_w3_lr_b9ea26c.log。提交 b9ea26c 已推送，AutoDL 经校验的单提交 Git bundle 快进部署。本地5项、服务器6项CPU测试及四组参数预检通过，验证集1053题均有效。第一组英文训练4918题、1,864,963参数、读写均1e-4、七组梯度非零。

2027-01-01 17:42:17 +08 第17项完成，slake_en_w3_lr_20270101_132312_733119，shutdown=0。按第5轮正确数选 SLAKE-English 读写头 5e-4，seed44 为843/1053。第18项复用该组权重，补第3、4轮英文短答验证后按04选轮。没有启动后续任务。

2027-01-01 18:23:10 +08 第17项补充验证，单次授权串行复用上述 W3 P20 seed44 第5轮四组权重，1e-4 → 2e-4 → 3e-4 → 5e-4，仅移除英文短答指令，SLAKE-English Validation 1053题，greedy32、raw。输出 pathvqa/outputs/阶段一/WG/slake_en_w3_no_instruction_20270101_182310_742442，PID 742446，shutdown=0。

2027-01-01 18:32:37 +08 第17项补充验证完成，slake_en_w3_no_instruction_20270101_182310_742442，shutdown=0。四组无指令验证首位仍为 5e-4，863/1053，原第17项英文短答选参结论保留。

2027-01-01 第18项 SLAKE-English seed44，四档验证结束后统一原问题无额外短答指令。W3 P20 5e-4 补验第3、4轮，复用无指令第5轮 → LoRA-r2 全模型注意力 1e-4（1×32）→ CoCoOp P20 h354 0.3/3e-4（2×16）。两条基线均原始监督、五轮、英文4918题、data42。三者验证1053题 raw greedy32，按第3/4/5轮正确数选轮，同分取早，仅 Validation，shutdown=0。

2027-01-01 19:36:31 +08 第18项 SLAKE-English seed44 已启动，PID 745791，shutdown=0，73d4d3b，目录 pathvqa/outputs/阶段一/WG/slake_en_main44_20270101_193631_745791，日志同级 slake_en_main44_73d4d3b.log。两端8项测试通过，CPU核验4918道唯一英文训练题、两条基线输入字段及标签，W3已核实第5轮863/1053，第3轮预检1053题有效。

2027-01-01 22:36:07 +08 第18项 SLAKE-English seed44 完成，W3/LoRA-r2/CoCoOp h354 分别选第5/5/4轮，863/869/858 题。

2027-01-02 单次队列 19→24/25→22（部分），10次训练、46次验证。SLAKE-English seed45、46 各跑 W3 P20 5e-4、LoRA-r2、CoCoOp h354，沿用第18项。PathVQA 单头17、三头17/17/17 各复用44并训练45/46。C-qmap、C-gate 各复用44–46。每个旧权重复用第5轮，补第3/4轮。统一无附加指令 Validation，按正确数选第3/4/5轮，同分取早，shutdown=0。

2027-01-02 10:32:39 +08 已启动 revision_day19_20270102_103239_770638，PID 770638，提交 25e7388，shutdown=0。根目录 pathvqa/outputs/阶段一/WG/，总日志 revision_day19_25e7388.log，队列内 current、各组 selection.json 和汇总 selection.json。两端11项测试通过，8组历史权重、10组新训练参数已校验，首项 SLAKE-English W3 seed45。

2027-01-02 第24a项 Single17-FixedGate seed44，单次授权接在 revision_day19_20270102_103239_770638 全部成功后，shutdown=0。PathVQA W3 Single17 共享三个可学习门控 logits，保留问题 Query、三路投影及分组写入，1,565,315 参数。沿用 data42、90/10、读写3e-4、2×16、5轮，Validation 原问题 raw greedy32，第3/4/5轮择优，同分取早。

2027-01-02 11:00:10 +08 第24a项已挂接，PID 771665，状态 waiting_for_parent，提交 776490b。目录 pathvqa/outputs/阶段一/WG/single17_fixedgate_after_revision_day19_20270102_103239_770638，旁置同名 .log。仅原队列成功且18组记录齐全后启动，shutdown=0。原队列 PID 770638 持锁，首项 W3 seed45 340/770。部署后续子进程将使用新版代码，原实验配置保持一致。本地14项、服务器CPU 16项测试通过。

2027-01-02 18:39:47 +08 第19项 SLAKE-English 完成。W3、r2、h354 的 seed45 各选第4、5、5轮，seed46 均选第5轮。原队列已转入 PathVQA Single17 seed44 补验证，Single17-FixedGate 仍在等待原队列成功结束。

2027-01-03 K1 单次授权，插入 revision_day19 的 Single17 seed46 选轮之后、Triple17 seed44 第3轮模型加载之前。W3 P20 SLAKE-English seed44/data42 原始 token mean，读写5e-4、2×16、五轮、原问题 Validation raw greedy32，第3/4/5轮按正确数选轮，同分取早。与第18项 W3 90/10 比较。保留原队列锁及 Single17-FixedGate 接续，shutdown=0。
