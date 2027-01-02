## 2026-10-09 V10修正版五轮/七轮既有轨迹CPU只读对比完成

精确绑定PathVQA44/42两次运行：五轮 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548`（commit4838875e385650d121319599fe776a1f5215733e），七轮 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_7ep_seed44_20261009_151030_637257`（b2724f30e18f8b559fa97dd6550677953a87226c），服务器均pathvqa/outputs/v10_head_fixed/下。仅复制既有train.log/report/state/diagnostics及六份Validation summary，Windows NumPy/Pillow计算，无模型/GPU操作、无服务器写入。两报告仅实验名/预算/保存轮数/commit/训练汇总不同；1691043参数、44/42、batch2/accum16、TF5/Accelerate1.12、归一化False、初始化审计相同；未保存数据hash/逐batch顺序，首条前向标量完全相同但初始裁剪后分组梯度略有差异，不宣称反向逐位一致。

3075/warmup93与4305/warmup130，实际分组LR由已记录P20 LR和组基础LR重建并验证step−1线性因子。最早存档loss在update20已分岔3.89994/4.22554，裁剪前梯度9.038/23.337；update21 P20 RMS .138710/.097986、偏移.244323/.227782，而摘要/融合熵差极小。第1轮5/11/17层权重均值五轮.181/.337/.482、七轮.277/.375/.348。七轮第5轮仍约29.49%基础LR，非原五轮续训；同期loss窗口均值.583579高于原五轮.561589。e5 Overall56.4307对旧58.6835下降2.2528pp，已有配对CI[-3.1200,-1.3895]（引用旧统计，不重跑）。

七轮e5/6/7：Overall56.4307/55.7437/55.8396；YesNo89.6000/89.3120/89.9520；FF23.3567/22.2719/21.8251；what19.1130/17.6609/17.3862；where56.7237/57.2127/55.5012。同期loss均值.583579/.539088/.501028；融合熵.640369/.616685/.629579；偏移/P20 .358275/.367037/.355035；LN后约1。裁剪前梯度中位数.538864/.624449/.711785，超过1的记录1/30、2/31、3/31，不是全步裁剪率。各组裁剪后梯度另图展示，不与Trainer裁剪前混用。

结论：前五轮已走不同优化轨迹，后两轮loss继续下降但开放回答继续恶化；无持续地图集中、比例爆炸或长期裁剪限制的直接证据。调度/早期前缀与层门控分岔是线索，不能单独证实过拟合、定位失败或具体LR根因。所有激活来自变化minibatch，缺固定样本向量，不补模型。产物 `pathvqa/outputs/v10_5ep_7ep_cpu_comparison_20261009/`：10张叠加图、index.html、report.md、comparison.json（逐轮分位数/全部梯度组/协议/来源SHA256/缺失项）。相关CPU脚本diagnostics/compare_v10_archived_curves.py；本次结束，不启动训练或增加计划；账本按规则随下次相关代码提交。

## 2026-10-09 V10条件头修正版7轮完成：负结果

实验 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_7ep_seed44`，PathVQA model seed44/data seed42，从零7轮，保存及完整Validation评估5/6/7（6259题/832图），固定epoch7主结果。唯一配置改动为预算5→7及随总预算重排的3%warmup/linear；不等于原5轮checkpoint续训。结构、初始化、分组基础LR、batch2/累积16、归一化False保持，30个共有初值核验一致。

| checkpoint | Overall | Yes/No | Free-form | what | where |
| --- | ---: | ---: | ---: | ---: | ---: |
| epoch5 | 56.4307 | 89.6000 | 23.3567 | 19.1130 | 56.7237 |
| epoch6 | 55.7437 | 89.3120 | 22.2719 | 17.6609 | 57.2127 |
| epoch7（主） | 55.8396 | 89.9520 | 21.8251 | 17.3862 | 55.5012 |

对原修正版5轮58.6835：本次epoch5 Overall -2.252756pp，图像簇95%配对CI[-3.119999,-1.389499]；epoch6 -2.939767，CI[-3.873298,-2.017625]；epoch7 -2.843905，CI[-3.790938,-1.914693]。epoch7 Yes/No -0.2880，CI[-1.277142,0.705168]；Free-form -5.392470，CI[-6.990996,-3.816776]；what -4.709576，CI[-6.383886,-3.046664]；where -11.491443，CI[-16.381418,-6.811418]。对原V1五轮seed44 Overall -3.498961，CI[-4.414125,-2.582697]。配对10000次/seed42；分项探索性。epoch7独立95%CI[54.3426,57.3278]，2000次/seed42/832图；其他所有分轮、分项、配对精确数值及运行元数据保留在 `pathvqa/outputs/cpu_curve_audit_20261009/v10_7ep_user_result.json`（用户附件首条完整JSON）。

参数1691043，训练15073.5807秒，平均train_loss0.6558331658477429，峰值25000120320bytes；commit b2724f30e18f8b559fa97dd6550677953a87226c；Torch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0。输出根 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_7ep_seed44_20261009_151030_637257`；checkpoint `checkpoints/epoch_N`，预测/summary `eval_validation/epoch_N/pathvqa_predictions.json`及`pathvqa_summary.json`。

结论：七轮配置失败，主要损失来自开放回答；在epoch5已劣于原5轮计划，不能只归因额外两轮。5→7轮开放回答继续下降，但缺逐步训练loss/梯度/地图诊断，尚不能确定过拟合、优化路径/尺度或地图集中等机制；不能据此宣称Meta-Net LR3e-4本身过高或共同Value是根因。保留原五轮修正版及V1，停止加轮数；余下一试待用户选择。助手仅CPU读取/账本记录，无GPU操作，无仅账本commit/push。

## 2026-10-09 V10条件头修正版：既有epoch3/4完整Validation补评估完成

实验 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44`；PathVQA model seed44/data seed42。用户回传既有epoch3/4 checkpoint完整Validation结果，6259题/832图；仅改变被评估checkpoint轮数，没有新训练/结构/监督改动，epoch5仍为预定主结果。输出根 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548/epoch3_4_validation_20261009_143119`；各轮 `epoch_3` / `epoch_4` 下保存pathvqa_predictions.json及pathvqa_summary.json。epoch5复用原eval_validation/epoch_5产物，不重新评分。

| Epoch | Overall | Yes/No | Free-form | how | other | what | when | where | why |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 57.1337 | 89.0880 | 25.2712 | 9.3023 | 7.1429 | 19.5055 | 0 | 68.7042 | 4.7619 |
| 4 | 58.0284 | 89.9200 | 26.2285 | 8.5271 | 14.2857 | 21.0361 | 0 | 66.5037 | 4.7619 |
| 5（既有主结果） | 58.6835 | 90.2400 | 27.2176 | 10.0775 | 14.2857 | 22.0958 | 0 | 66.9927 | 4.7619 |

epoch4独立图像簇95%CI[56.60,59.46]（用户显示精度），832簇；未回传epoch3 CI或轮间配对统计，不补造。epoch4 TTFT mean/p50/p95/min/max=.051842/.051475/.054881/.036814/.306499秒；TPOT=.019864秒/token，50.342token/s；request mean/p50/p95/min/max=.103692/.0913/.154115/.061564/.455957秒，6259请求。

诊断：Overall逐轮+0.8947/+0.6551pp，Free-form+0.9573/+0.9891pp，what+1.5306/+1.0597pp；where68.7042→66.5037→66.9927，并非各子组同步改善。结合既有训练loss下降，支持该运行到epoch5仍有验证收益，尚未观察到Overall在3–5轮转为过拟合；不证明epoch6+继续提升、不证明加大学习率有效，不把轮间点差当显著差异。单seed且检查了Validation，后续延长属于新增调参实验，应另行授权与记录。助手只本机记录/读取，无GPU操作；不创建仅账本提交或推送。

# MMRL Experiment Ledger

## 2026-10-09 条件头修正版七轮：代码准备，尚未运行

实验 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_7ep_seed44`，PathVQA44/42，从零训练；唯一改变总预算5→7，3%warmup/线性衰减随七轮终点重算。结构/共有初值/分组基础LR（Meta3e-4、LN1e-4、P20.3、S8 3e-5、其余1e-4）、batch2/累积16、AdamW/clip1/监督/mask和归一化False均沿用修正版。参数1,691,043。保存并完整Validation评估epoch5/6/7，epoch7预定主结果，不挑最高轮次；分别对既有修正版五轮58.6835及V1五轮59.3386配对图像簇10000/seed42，五个既定分项，子组与5/6轮趋势探索性。独立预算/保存/回调/报告配置，不只是改实验名。

输出 `pathvqa/outputs/v10_head_fixed/<7ep_experiment>_<timestamp>/`，实际目录/提交/训练成本/分数待用户执行回传。保留原训练诊断，CPU绘图从真实state.max_steps及报告warmup比例取坐标，不写死3075/93，末轮loss窗口亦动态。Windows本机语法/Bash及复用既有五轮日志绘图检查通过；没有七轮张量运行或新成绩。启动 `bash pathvqa/run_v10_head_fixed_7ep_seed44.sh`，所有GPU用户执行；失败即停，不重试/关机/Test/其他seed，不自动安排最后候选。结果和失败回传后追加两账本及计划，不覆盖旧五轮产物。

## 2026-10-09 条件头修正版训练曲线CPU只读分析完成

绑定 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548`，目录位于服务器pathvqa/outputs/v10_head_fixed；PathVQA44/42，固定epoch5 Validation已有Overall58.6835/Yes-No90.2400/Free-form27.2176，本次未重新评分或推理。SSH只读复制4份日志到本机 `pathvqa/outputs/cpu_curve_audit_20261009/`，生成四组PNG、index.html、report.md、curve_analysis.json与重建LR CSV；源码 `diagnostics/plot_v10_training_logs.py` 不导入torch/CUDA。执行commit4838875e385650d121319599fe776a1f5215733e，实际参数1,691,043、3075步/五轮、训练10773.9051秒、日志峰值23.2832GiB；Torch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0，归一化False、Trainer16/Accelerate1，共有30张量初值核验已记录通过。未执行任何GPU/服务器写入。

- loss/LR：93步warmup；实际optimizer日志与报告基础LR一致，P20 .3/S8 3e-5/Meta-Net3e-4/其余1e-4。Trainer记录的是第一组P20；共同factor重建分组LR，与线性scheduler step−1位置吻合（误差1.11e-16），不是直接逐组逐步LR观测。按日志epoch分组的20步窗口均值0.9361/.7110/.6591/.6076/.5616；末轮前半.5752、后半.5480，仍缓慢下降，不能保证多训Validation收益。
- 梯度：裁剪前总范数与裁剪后组范数分图；warmup后149个采样点1个>1（0.67%），中位数.4359、P90 .6188、max1.6065，未见长期clip限制。每20步采样非完整步史；callback rawstep k对应更新k+1，不混为同一步。Meta-Net组范数较大不等于性能或AdamW更新贡献最大。
- 尺度：LN前RMS中位数.4699、LN后.9996；偏移/P20初始化9.435迅速降低，末次.3232、中位数.3990。偏移RMS .2049→1.4463，P20 .0217→4.4749；无后期持续尺度爆炸证据。
- 地图：有效融合merger网格归一化熵.99998→.6410，中位数.7677；层17均重.5207，末次层5/11/17=.2703/.2297/.5000。形成非均匀选择，不证明定位有效或层17贡献最大。摘要RMS .4180→.4857，但变化mini-batch混杂，缺少向量/固定样本轨迹，不能分析真实摘要方向变化。逐层合并地图熵、逐步组LR和全步裁剪亦未保存，明确缺失，不补跑。

本次仅轨迹描述，无新训练/消融/seed/Test；不直接归因为优化失稳，不自动安排延长训练。来源SHA256及完整数值分位数保存在本机curve_analysis.json；历史成绩不改。

## 2026-10-09 V10条件头修正版完成：PathVQA seed44固定epoch5 Validation

实验 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44`；用户回传完整summary、两组配对与train_report。本条覆盖此前同名“仅准备/尚未运行”状态，不删除历史。PathVQA model seed44/data seed42，19654 Train样本，从零5轮，保存3/4/5，固定epoch5完整Validation6259题/832图，不跑Test/其他seed。受控改动：原V10融合摘要增加LN2560、Meta-Net输出恢复默认Linear权重与bias初始化、Meta-Net LR1e-4→3e-4，新增LN LR1e-4；地图/Visual18/P20及其他协议保持，三项组合不能分别归因。

成绩：Overall **58.68349576609682**（显示58.6835），Yes/No90.2400，Free-form27.2176；how10.0775/other14.2857/what22.0958/when0/where66.9927/why4.7619/yes-no90.24。Free-form题型macro19.7023。独立图像簇95%CI[57.2044,60.1183]，2000次/seed42。

| 对照 | 分组 | delta(pp) | 95%图像簇配对CI | 修正版独占/对照独占 | McNemar exact p | 探索性 |
| --- | --- | ---: | --- | ---: | ---: | --- |
| v10 | overall | 0.9745965809 | [0.1117091179, 1.8222379228] | 360/299 | 0.019356622451895497 | False |
| v10 | yes_no | 0.6080000000 | [-0.3599535370, 1.6394102372] | 133/114 | 0.25203054645422135 | True |
| v10 | free_form | 1.3401403957 | [-0.0325849666, 2.7103467083] | 227/185 | 0.043260411200230275 | True |
| v10 | what | 1.2951334380 | [-0.0404537592, 2.6650884289] | 166/133 | 0.06404566585485909 | True |
| v10 | where | 1.7114914425 | [-3.1784841076, 6.6176470588] | 56/49 | 0.5583942911655908 | True |
| v1 | overall | -0.6550567183 | [-1.5107916235, 0.1788595540] | 286/327 | 0.1061075986504401 | False |
| v1 | yes_no | -0.6400000000 | [-1.6594797352, 0.3852482284] | 107/127 | 0.21412325762860127 | True |
| v1 | free_form | -0.6700701978 | [-2.0395161150, 0.6974725045] | 179/200 | 0.30425909881582563 | True |
| v1 | what | 0.0392464678 | [-1.3991943652, 1.4853564260] | 149/148 | 1.0 | True |
| v1 | where | -5.3789731051 | [-9.5354523227, -1.2254901961] | 26/48 | 0.014079981429530057 | True |

配对均为10000次、seed42、image_id簇；Overall6259题/832簇，Yes/No3125/810，Free-form3134/821，what2548/817，where409/408。原V10 seed44 Overall57.70889918517335、原V1 seed44 Overall59.33855248442243；相对V10净增61题，相对V1净少41题。

运行：commit `4838875e385650d121319599fe776a1f5215733e`；torch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0；实际参数1,691,043，训练10773.9051秒，train_loss0.6936398631770436，峰值GPU 25000120320bytes（23.283176GiB）。30个共有初值核验一致；输出weight实际std0.0456634499，bias RMS0.0456702374，summary LN默认weight1/bias0/eps1e-5。

协议：bf16、max_length2048、workers2，AdamW betas(.9,.999)/eps1e-8/WD0，batch2/accum16、warmup3%/linear、clip1；model_accepts_loss_kwargs=False、Accelerate内部累积1，等权microbatch均值归一化。P20 .3/S8 3e-5/Av10 1e-4/question_context 1e-4/maps 1e-4/layer_condition 1e-4/Meta-Net 3e-4/LN 1e-4。

输出根：`/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548`；checkpoint `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548/checkpoints/epoch_5`；`eval_validation/epoch_5/pathvqa_predictions.json`及`pathvqa_summary.json`。TTFT mean0.050917s，TPOT0.019453s/token（51.406token/s），request mean0.101243s；跨运行硬件/环境未经统一核验，不据此宣称速度变化。

解释：该配置相对原V10 Overall配对CI低端为+0.1117，支持同seed整体改善；相对V1 Overall点估计仍低0.6551pp、CI跨零，不等于非劣或性能相同。相对V1的where下降5.3790pp、探索性CI低于零。尚不能确认学习率是主要原因、地图瓶颈已解决或跨seed稳定。下一步优先读取既有trainer/trainer_state.json和v10_diagnostics.jsonl绘制loss/LR/裁剪前总梯度与裁剪后分组梯度/LN与偏移尺度/地图有效熵；本次未回传轨迹，未绘制实际曲线，不自动安排新训练。

<details>
<summary>完整用户回传原文（含所有精确统计和运行元数据）</summary>

~~~~text
========== PathVQA Evaluation ==========
Overall Accuracy: 58.68
Yes/No Accuracy: 90.24
Free-form Accuracy: 27.22
Per Question Type: {'how': 10.0775, 'other': 14.2857, 'what': 22.0958, 'when': 0.0, 'where': 66.9927, 'why': 4.7619, 'yes/no': 90.24}
Image-clustered 95% CI: [57.20, 60.12] clusters=832
TTFT: {'count': 6259, 'mean': 0.050917, 'p50': 0.050641, 'p95': 0.053224, 'min': 0.036142, 'max': 0.33747}
TPOT: 0.019453 s/token, 51.406 token/s
Request Latency: {'count': 6259, 'mean': 0.101243, 'p50': 0.08928, 'p95': 0.149458, 'min': 0.060399, 'max': 0.430377}
Predictions: /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548/eval_validation/epoch_5/pathvqa_predictions.json
Summary: /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548/eval_validation/epoch_5/pathvqa_summary.json
[PATHVQA_PAIRED_COMPARISON] group=overall n=6259 clusters=832 baseline=57.7089 variant=58.6835 delta=+0.9746 variant_only=360 baseline_only=299 ci={'confidence_level': 0.95, 'lower': 0.11170911785567676, 'upper': 1.8222379228497967, 'iterations': 10000, 'seed': 42, 'image_clusters': 832}
[PATHVQA_PAIRED_COMPARISON] group=yes_no n=3125 clusters=810 baseline=89.6320 variant=90.2400 delta=+0.6080 variant_only=133 baseline_only=114 ci={'confidence_level': 0.95, 'lower': -0.359953537031513, 'upper': 1.639410237192952, 'iterations': 10000, 'seed': 42, 'image_clusters': 810}
[PATHVQA_PAIRED_COMPARISON] group=free_form n=3134 clusters=821 baseline=25.8775 variant=27.2176 delta=+1.3401 variant_only=227 baseline_only=185 ci={'confidence_level': 0.95, 'lower': -0.03258496664800933, 'upper': 2.710346708334561, 'iterations': 10000, 'seed': 42, 'image_clusters': 821}
[PATHVQA_PAIRED_COMPARISON] group=what n=2548 clusters=817 baseline=20.8006 variant=22.0958 delta=+1.2951 variant_only=166 baseline_only=133 ci={'confidence_level': 0.95, 'lower': -0.040453759151467414, 'upper': 2.6650884288694137, 'iterations': 10000, 'seed': 42, 'image_clusters': 817}
[PATHVQA_PAIRED_COMPARISON] group=where n=409 clusters=408 baseline=65.2812 variant=66.9927 delta=+1.7115 variant_only=56 baseline_only=49 ci={'confidence_level': 0.95, 'lower': -3.1784841075794623, 'upper': 6.617647058823529, 'iterations': 10000, 'seed': 42, 'image_clusters': 408}
[PATHVQA_PAIRED_COMPARISON] group=overall n=6259 clusters=832 baseline=59.3386 variant=58.6835 delta=-0.6551 variant_only=286 baseline_only=327 ci={'confidence_level': 0.95, 'lower': -1.5107916234561787, 'upper': 0.17885955401498577, 'iterations': 10000, 'seed': 42, 'image_clusters': 832}
[PATHVQA_PAIRED_COMPARISON] group=yes_no n=3125 clusters=810 baseline=90.8800 variant=90.2400 delta=-0.6400 variant_only=107 baseline_only=127 ci={'confidence_level': 0.95, 'lower': -1.6594797352123056, 'upper': 0.38524822841452755, 'iterations': 10000, 'seed': 42, 'image_clusters': 810}
[PATHVQA_PAIRED_COMPARISON] group=free_form n=3134 clusters=821 baseline=27.8877 variant=27.2176 delta=-0.6701 variant_only=179 baseline_only=200 ci={'confidence_level': 0.95, 'lower': -2.039516115001131, 'upper': 0.6974725044899934, 'iterations': 10000, 'seed': 42, 'image_clusters': 821}
[PATHVQA_PAIRED_COMPARISON] group=what n=2548 clusters=817 baseline=22.0565 variant=22.0958 delta=+0.0392 variant_only=149 baseline_only=148 ci={'confidence_level': 0.95, 'lower': -1.3991943652084513, 'upper': 1.4853564259907093, 'iterations': 10000, 'seed': 42, 'image_clusters': 817}
[PATHVQA_PAIRED_COMPARISON] group=where n=409 clusters=408 baseline=72.3716 variant=66.9927 delta=-5.3790 variant_only=26 baseline_only=48 ci={'confidence_level': 0.95, 'lower': -9.535452322738386, 'upper': -1.2254901960784315, 'iterations': 10000, 'seed': 42, 'image_clusters': 408}
[V10_HEAD_FIXED_DONE] {"summary": {"count": 6259, "overall_accuracy": 58.6835, "yes_no_accuracy": 90.24, "free_form_accuracy": 27.2176, "per_answer_type_accuracy": {"free-form": 27.2176, "yes/no": 90.24}, "per_question_type_accuracy": {"how": 10.0775, "other": 14.2857, "what": 22.0958, "when": 0.0, "where": 66.9927, "why": 4.7619, "yes/no": 90.24}, "free_form_question_type_macro_accuracy": 19.7023, "clustered_bootstrap": {"point_estimate": 58.6835, "confidence_level": 0.95, "lower": 57.2044, "upper": 60.1183, "iterations": 2000, "seed": 42, "image_clusters": 832}, "backend": "v10-head-fixed", "base_model": "/root/autodl-tmp/model", "checkpoint": "/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548/checkpoints/epoch_5", "v0_intervention": "normal", "v0_question_mask_policy": "independent_raw_question_ids_no_prefill_write_mapping", "question_source_policy": "independent_raw_question_ids_no_prefill_write_mapping", "dynamic_prompt_component_checkpoint": null, "dynamic_prompt_components": [], "data_root": "/root/autodl-tmp/dataset/pathVQA", "split": "validation", "max_new_tokens": 32, "temperature": 0.0, "answer_mode": "raw", "instruction": "short-answer", "partial_evaluation": false, "timing": {"methodology": {"warmup_runs_excluded": 3, "ttft": "generate start to first generated-token logits ready", "tpot": "token-count-weighted interval between later token logits", "request": "model interface call including preprocessing and decoding", "timing_methods": {"cuda-events-logits-ready-v2": 6259}}, "successful_requests": 6259, "model_timed_requests": 6259, "generated_tokens": 17923, "subsequent_tokens": 11664, "ttft_seconds": {"count": 6259, "mean": 0.050917, "p50": 0.050641, "p95": 0.053224, "min": 0.036142, "max": 0.33747}, "tpot_per_request_seconds": {"count": 6259, "mean": 0.019474, "p50": 0.01943, "p95": 0.019749, "min": 0.018821, "max": 0.035289}, "tpot_weighted_seconds": 0.019453, "decode_tokens_per_second": 51.406, "generation_seconds": {"count": 6259, "mean": 0.087348, "p50": 0.071151, "p95": 0.133919, "min": 0.055173, "max": 0.418857}, "request_seconds": {"count": 6259, "mean": 0.101243, "p50": 0.08928, "p95": 0.149458, "min": 0.060399, "max": 0.430377}, "model_generated_tokens_per_second": 32.783, "end_to_end_generated_tokens_per_second": 28.284}}, "comparisons": {"v10": {"experiment": "pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44", "baseline": "pathvqa_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44", "bootstrap": {"unit": "image_id", "iterations": 10000, "seed": 42}, "validation_summary": {"count": 6259, "overall_accuracy": 58.6835, "yes_no_accuracy": 90.24, "free_form_accuracy": 27.2176, "per_answer_type_accuracy": {"free-form": 27.2176, "yes/no": 90.24}, "per_question_type_accuracy": {"how": 10.0775, "other": 14.2857, "what": 22.0958, "when": 0.0, "where": 66.9927, "why": 4.7619, "yes/no": 90.24}, "free_form_question_type_macro_accuracy": 19.7023, "clustered_bootstrap": {"point_estimate": 58.6835, "confidence_level": 0.95, "lower": 57.2044, "upper": 60.1183, "iterations": 2000, "seed": 42, "image_clusters": 832}, "backend": "v10-head-fixed", "base_model": "/root/autodl-tmp/model", "checkpoint": "/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548/checkpoints/epoch_5", "v0_intervention": "normal", "v0_question_mask_policy": "independent_raw_question_ids_no_prefill_write_mapping", "question_source_policy": "independent_raw_question_ids_no_prefill_write_mapping", "dynamic_prompt_component_checkpoint": null, "dynamic_prompt_components": [], "data_root": "/root/autodl-tmp/dataset/pathVQA", "split": "validation", "max_new_tokens": 32, "temperature": 0.0, "answer_mode": "raw", "instruction": "short-answer", "partial_evaluation": false, "timing": {"methodology": {"warmup_runs_excluded": 3, "ttft": "generate start to first generated-token logits ready", "tpot": "token-count-weighted interval between later token logits", "request": "model interface call including preprocessing and decoding", "timing_methods": {"cuda-events-logits-ready-v2": 6259}}, "successful_requests": 6259, "model_timed_requests": 6259, "generated_tokens": 17923, "subsequent_tokens": 11664, "ttft_seconds": {"count": 6259, "mean": 0.050917, "p50": 0.050641, "p95": 0.053224, "min": 0.036142, "max": 0.33747}, "tpot_per_request_seconds": {"count": 6259, "mean": 0.019474, "p50": 0.01943, "p95": 0.019749, "min": 0.018821, "max": 0.035289}, "tpot_weighted_seconds": 0.019453, "decode_tokens_per_second": 51.406, "generation_seconds": {"count": 6259, "mean": 0.087348, "p50": 0.071151, "p95": 0.133919, "min": 0.055173, "max": 0.418857}, "request_seconds": {"count": 6259, "mean": 0.101243, "p50": 0.08928, "p95": 0.149458, "min": 0.060399, "max": 0.430377}, "model_generated_tokens_per_second": 32.783, "end_to_end_generated_tokens_per_second": 28.284}}, "groups": {"overall": {"count": 6259, "baseline_accuracy": 57.70889918517335, "variant_accuracy": 58.68349576609682, "delta": 0.9745965809234676, "variant_only_correct": 360, "baseline_only_correct": 299, "mcnemar_exact_p": 0.019356622451895497, "clustered_paired_delta_ci": {"confidence_level": 0.95, "lower": 0.11170911785567676, "upper": 1.8222379228497967, "iterations": 10000, "seed": 42, "image_clusters": 832}, "question_count": 6259, "image_clusters": 832, "exploratory": false}, "yes_no": {"count": 3125, "baseline_accuracy": 89.632, "variant_accuracy": 90.24, "delta": 0.6079999999999899, "variant_only_correct": 133, "baseline_only_correct": 114, "mcnemar_exact_p": 0.25203054645422135, "clustered_paired_delta_ci": {"confidence_level": 0.95, "lower": -0.359953537031513, "upper": 1.639410237192952, "iterations": 10000, "seed": 42, "image_clusters": 810}, "question_count": 3125, "image_clusters": 810, "exploratory": true}, "free_form": {"count": 3134, "baseline_accuracy": 25.87747287811104, "variant_accuracy": 27.217613273771537, "delta": 1.340140395660498, "variant_only_correct": 227, "baseline_only_correct": 185, "mcnemar_exact_p": 0.043260411200230275, "clustered_paired_delta_ci": {"confidence_level": 0.95, "lower": -0.03258496664800933, "upper": 2.710346708334561, "iterations": 10000, "seed": 42, "image_clusters": 821}, "question_count": 3134, "image_clusters": 821, "exploratory": true}, "what": {"count": 2548, "baseline_accuracy": 20.800627943485086, "variant_accuracy": 22.09576138147567, "delta": 1.2951334379905823, "variant_only_correct": 166, "baseline_only_correct": 133, "mcnemar_exact_p": 0.06404566585485909, "clustered_paired_delta_ci": {"confidence_level": 0.95, "lower": -0.040453759151467414, "upper": 2.6650884288694137, "iterations": 10000, "seed": 42, "image_clusters": 817}, "question_count": 2548, "image_clusters": 817, "exploratory": true}, "where": {"count": 409, "baseline_accuracy": 65.28117359413203, "variant_accuracy": 66.99266503667482, "delta": 1.711491442542794, "variant_only_correct": 56, "baseline_only_correct": 49, "mcnemar_exact_p": 0.5583942911655908, "clustered_paired_delta_ci": {"confidence_level": 0.95, "lower": -3.1784841075794623, "upper": 6.617647058823529, "iterations": 10000, "seed": 42, "image_clusters": 408}, "question_count": 409, "image_clusters": 408, "exploratory": true}}}, "v1": {"experiment": "pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44", "baseline": "pathvqa_v1_norm_fixed_5ep_seed44", "bootstrap": {"unit": "image_id", "iterations": 10000, "seed": 42}, "validation_summary": {"count": 6259, "overall_accuracy": 58.6835, "yes_no_accuracy": 90.24, "free_form_accuracy": 27.2176, "per_answer_type_accuracy": {"free-form": 27.2176, "yes/no": 90.24}, "per_question_type_accuracy": {"how": 10.0775, "other": 14.2857, "what": 22.0958, "when": 0.0, "where": 66.9927, "why": 4.7619, "yes/no": 90.24}, "free_form_question_type_macro_accuracy": 19.7023, "clustered_bootstrap": {"point_estimate": 58.6835, "confidence_level": 0.95, "lower": 57.2044, "upper": 60.1183, "iterations": 2000, "seed": 42, "image_clusters": 832}, "backend": "v10-head-fixed", "base_model": "/root/autodl-tmp/model", "checkpoint": "/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548/checkpoints/epoch_5", "v0_intervention": "normal", "v0_question_mask_policy": "independent_raw_question_ids_no_prefill_write_mapping", "question_source_policy": "independent_raw_question_ids_no_prefill_write_mapping", "dynamic_prompt_component_checkpoint": null, "dynamic_prompt_components": [], "data_root": "/root/autodl-tmp/dataset/pathVQA", "split": "validation", "max_new_tokens": 32, "temperature": 0.0, "answer_mode": "raw", "instruction": "short-answer", "partial_evaluation": false, "timing": {"methodology": {"warmup_runs_excluded": 3, "ttft": "generate start to first generated-token logits ready", "tpot": "token-count-weighted interval between later token logits", "request": "model interface call including preprocessing and decoding", "timing_methods": {"cuda-events-logits-ready-v2": 6259}}, "successful_requests": 6259, "model_timed_requests": 6259, "generated_tokens": 17923, "subsequent_tokens": 11664, "ttft_seconds": {"count": 6259, "mean": 0.050917, "p50": 0.050641, "p95": 0.053224, "min": 0.036142, "max": 0.33747}, "tpot_per_request_seconds": {"count": 6259, "mean": 0.019474, "p50": 0.01943, "p95": 0.019749, "min": 0.018821, "max": 0.035289}, "tpot_weighted_seconds": 0.019453, "decode_tokens_per_second": 51.406, "generation_seconds": {"count": 6259, "mean": 0.087348, "p50": 0.071151, "p95": 0.133919, "min": 0.055173, "max": 0.418857}, "request_seconds": {"count": 6259, "mean": 0.101243, "p50": 0.08928, "p95": 0.149458, "min": 0.060399, "max": 0.430377}, "model_generated_tokens_per_second": 32.783, "end_to_end_generated_tokens_per_second": 28.284}}, "groups": {"overall": {"count": 6259, "baseline_accuracy": 59.33855248442243, "variant_accuracy": 58.68349576609682, "delta": -0.6550567183256106, "variant_only_correct": 286, "baseline_only_correct": 327, "mcnemar_exact_p": 0.1061075986504401, "clustered_paired_delta_ci": {"confidence_level": 0.95, "lower": -1.5107916234561787, "upper": 0.17885955401498577, "iterations": 10000, "seed": 42, "image_clusters": 832}, "question_count": 6259, "image_clusters": 832, "exploratory": false}, "yes_no": {"count": 3125, "baseline_accuracy": 90.88, "variant_accuracy": 90.24, "delta": -0.6400000000000006, "variant_only_correct": 107, "baseline_only_correct": 127, "mcnemar_exact_p": 0.21412325762860127, "clustered_paired_delta_ci": {"confidence_level": 0.95, "lower": -1.6594797352123056, "upper": 0.38524822841452755, "iterations": 10000, "seed": 42, "image_clusters": 810}, "question_count": 3125, "image_clusters": 810, "exploratory": true}, "free_form": {"count": 3134, "baseline_accuracy": 27.887683471601786, "variant_accuracy": 27.217613273771537, "delta": -0.670070197830249, "variant_only_correct": 179, "baseline_only_correct": 200, "mcnemar_exact_p": 0.30425909881582563, "clustered_paired_delta_ci": {"confidence_level": 0.95, "lower": -2.039516115001131, "upper": 0.6974725044899934, "iterations": 10000, "seed": 42, "image_clusters": 821}, "question_count": 3134, "image_clusters": 821, "exploratory": true}, "what": {"count": 2548, "baseline_accuracy": 22.05651491365777, "variant_accuracy": 22.09576138147567, "delta": 0.03924646781789676, "variant_only_correct": 149, "baseline_only_correct": 148, "mcnemar_exact_p": 1.0, "clustered_paired_delta_ci": {"confidence_level": 0.95, "lower": -1.3991943652084513, "upper": 1.4853564259907093, "iterations": 10000, "seed": 42, "image_clusters": 817}, "question_count": 2548, "image_clusters": 817, "exploratory": true}, "where": {"count": 409, "baseline_accuracy": 72.37163814180929, "variant_accuracy": 66.99266503667482, "delta": -5.378973105134463, "variant_only_correct": 26, "baseline_only_correct": 48, "mcnemar_exact_p": 0.014079981429530057, "clustered_paired_delta_ci": {"confidence_level": 0.95, "lower": -9.535452322738386, "upper": -1.2254901960784315, "iterations": 10000, "seed": 42, "image_clusters": 408}, "question_count": 409, "image_clusters": 408, "exploratory": true}}}}, "train_report": {"experiment": "pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44", "method": "visual_selection_v10_condition_head_fixed", "dataset": "PathVQA", "model_seed": 44, "data_seed": 42, "epochs": 5, "saved_epochs": [3, 4, 5], "train_split": "train", "languages": "all", "train_samples": 19654, "train_manifest": null, "base_model": "/root/autodl-tmp/model", "max_length": 2048, "workers": 2, "bf16": true, "trainable_parameters": {"p20": 51200, "visual_s8": 8192, "visual_av10": 10240, "question_context": 345088, "maps": 448896, "layer_condition": 387, "meta_net": 821920, "summary_norm": 5120}, "total_trainable_parameters": 1691043, "git_commit": "4838875e385650d121319599fe776a1f5215733e", "runtime_versions": {"torch": "2.8.0+cu128", "transformers": "5.0.0", "accelerate": "1.12.0"}, "train_metrics": {"train_runtime": 10773.9051, "train_samples_per_second": 9.121, "train_steps_per_second": 0.285, "total_flos": 0.0, "train_loss": 0.6936398631770436, "epoch": 5.0}, "peak_gpu_memory_bytes": 25000120320, "initialization": {"reference": "same_seed_original_V10", "shared_tensor_count": 30, "all_shared_initial_values_equal": true, "visual18_order": "S8_then_Av10", "visual18_init": "Normal(0,0.02)", "head_rng": "private_CPU_seed_equals_model_seed_global_state_restored", "meta_first_init": "nn.Linear_default", "meta_output_init": "nn.Linear_default", "meta_output_bias_zero": false, "meta_output_actual_std": 0.04566344991326332, "meta_output_bias_rms": 0.04567023739218712, "summary_norm_init": "LayerNorm_default_weight1_bias0_eps1e-5"}, "trainer_model_accepts_loss_kwargs": false, "accelerator_gradient_accumulation_steps": 1, "loss_accumulation_protocol": "equal_microbatch_mean_trainer_normalized", "optimizer": {"type": "AdamW", "betas": [0.9, 0.999], "eps": 1e-08, "weight_decay": 0.0, "per_device_batch_size": 2, "gradient_accumulation_steps": 16, "warmup_ratio": 0.03, "scheduler": "linear", "max_grad_norm": 1.0, "group_learning_rates": {"p20": 0.3, "visual_s8": 3e-05, "visual_av10": 0.0001, "question_context": 0.0001, "maps": 0.0001, "layer_condition": 0.0001, "meta_net": 0.0003, "summary_norm": 0.0001}}}, "controlled_change": "LN + default Meta-Net initialization + Meta-Net LR3e-4 combined"}
~~~~
</details>


## 2026-10-09 V10条件头修正版准备（未运行，无新成绩）

`pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44`：PathVQA model44/data42，从零5 epochs，固定epoch5完整Validation；仅组合摘要LN2560、Meta-Net两层默认Linear权重/bias初始化、Meta-Net LR3e-4（LN LR1e-4），原V10其余结构/共有初值/各组LR/监督/累积归一化及训练预算不变。预期1,691,043参数，启动模型/优化器按组核算；没有把CPU算术当作真实GPU实测。独立模型/config/weights/backend/入口，原模型保持原行为。相对既有V10 57.7089、V1 59.3386各自图像簇配对10000次/seed42；子组探索性，不能把组合收益归因单项。输出 `pathvqa/outputs/v10_head_fixed/<experiment>_<timestamp>/`，确切目录/执行commit/成绩/成本/预检实测待用户回传。保留地图/层权重/偏移与梯度诊断，补LN前后摘要RMS；首批与Trainer grad_norm裁剪前、组梯度回调裁剪后。CPU语法及参数算术检查；共有参数逐张量核对、真实前向梯度与cache检查由用户启动既有预检。无Test/其他seed/重试/关机，剩余候选未实施。

## 2026-10-08 PathVQA V10三seed代码准备（不是已完成实验）

实验 `pathvqa_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44`、seed45、seed46，尚无分数。保持已跑通V10结构/初始化/学习率，迁移到PathVQA；各自从零五轮，data42、batch2/累积16、归一化False，保存3/4/5，固定epoch5完整Validation，无Test/额外seed/调参。参数1,685,923。精确绑定同seed五轮V1既有产物（44目录20260926_2，45/46目录20260926），复用图像簇配对10000/seed42及全部题型；三项成功后mean±样本std(ddof=1)。输出 `pathvqa/outputs/v10/suite_<timestamp>/`。失败即停且保存错误退出码/未运行队列；本次专用入口用户启动后，无论成功失败均先落盘报告，再独立计时600秒关机，关机失败单列。实现和CPU检查不代表GPU预检/训练/评估已完成。结果回传后补精确分项/成本/提交与真实目录。

## 2026-10-01 SSH只读补齐原五轮V1产物身份

连接`connect.bjb1.seetacloud.com:50241`，只读JSON、日志、文件列表与torch.save ZIP CRC，无torch导入、模型前向、GPU调用或服务器文件写入。修复后的本机校验函数在内存中对真实文件执行，三个PathVQA身份校验及两套RSVQA完整既有评分校验均通过；这不是新训练或Test评估。

以下路径位于`pathvqa/outputs/visual_selection_prefix/`，均固定`checkpoints/epoch_5`，原V1 method、1864963参数、model seed如下/data42、5epochs、保存3/4/5、batch2/累积16、loss kwargs=False、Accelerate累积1。三个历史运行均明确记录torch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0；原日志确认P20 .3、S8 3e-5、Av10 1e-4，其余条件组1e-4。

| seed | 精确运行目录 | 实际训练提交 | 训练秒 | 报告峰值显存bytes | 已有Validation Overall |
|---|---|---|---:|---:|---:|
|44|pathvqa_v1_norm_fixed_5ep_seed44_20260926_2|2957ce297637d65a8dcdb5a075c1528072497590|10863.0715|25011373568|59.3386|
|45|pathvqa_v1_norm_fixed_5ep_seed45_20260926|f3b9c3922ec44f3388a43b6fc9cf50d28bf30672|10667.1862|25011373568|58.5077|
|46|pathvqa_v1_norm_fixed_5ep_seed46_20260926|548335ffa98594b478117139c80a5ff128cff8ce|10857.1599|25011373568|58.7314|

明确更正此前seed45/46路径/提交/版本“未知”状态：现由实际产物证实，历史分数不变。seed44前两个无后缀/`_1`目录无train_report，绑定完成的`_2`，不按最新选择。epoch5权重SHA256：44=`18ee0c0f2f3b41f107752b2d160c9c5154bc70b3d8366e5e04a7ba9df8e64aa2`，45=`ec5de2aec77e0783c340207ac51f4ef85f1af7ae5dc5c506170420583efd2796`，46=`ee2915d28a6b8b933cb51fef7682c4d467fe6b3c2651466d4db761b9704e11da`。入口已改为这三个精确路径，仍执行身份与归一化核验。

RSVQA V1 `rsvqa_v1_norm_fixed_5ep_b4a8_seed44_20260929`报告确认五轮、batch4/累积8、1864963参数，训练提交`1ae3d1362dddd9d9ec02074eb9bb45c24325e03e`、上述相同版本、训练10982.6985秒、报告峰值12892518912bytes。既有Test10004题/100图、OA85.0360/AA86.0812评分复核通过。RSVQA LoRA `rsvqa_lr_lora_full_model_attention_r8_b4a8_seed44_20260929`报告确认三轮/r8 alpha16/7077888参数/batch4累积8/归一化False、训练12284.0502秒；既有Test OA87.0552/AA87.7162评分复核通过。该LoRA报告未提供训练commit、运行版本或峰值显存，不补造。此次未新运行五项GPU任务，用户重启后产物仍独立保存。

## 2026-10-01 SSH只读补齐原五轮V1产物身份

连接`connect.bjb1.seetacloud.com:50241`，只读JSON、日志、文件列表与torch.save ZIP CRC，无torch导入、模型前向、GPU调用或服务器文件写入。修复后的本机校验函数在内存中对真实文件执行，三个PathVQA身份校验及两套RSVQA完整既有评分校验均通过；这不是新训练或Test评估。

以下路径位于`pathvqa/outputs/visual_selection_prefix/`，均固定`checkpoints/epoch_5`，原V1 method、1864963参数、model seed如下/data42、5epochs、保存3/4/5、batch2/累积16、loss kwargs=False、Accelerate累积1。三个历史运行均明确记录torch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0；原日志确认P20 .3、S8 3e-5、Av10 1e-4，其余条件组1e-4。

| seed | 精确运行目录 | 实际训练提交 | 训练秒 | 报告峰值显存bytes | 已有Validation Overall |
|---|---|---|---:|---:|---:|
|44|pathvqa_v1_norm_fixed_5ep_seed44_20260926_2|2957ce297637d65a8dcdb5a075c1528072497590|10863.0715|25011373568|59.3386|
|45|pathvqa_v1_norm_fixed_5ep_seed45_20260926|f3b9c3922ec44f3388a43b6fc9cf50d28bf30672|10667.1862|25011373568|58.5077|
|46|pathvqa_v1_norm_fixed_5ep_seed46_20260926|548335ffa98594b478117139c80a5ff128cff8ce|10857.1599|25011373568|58.7314|

明确更正此前seed45/46路径/提交/版本“未知”状态：现由实际产物证实，历史分数不变。seed44前两个无后缀/`_1`目录无train_report，绑定完成的`_2`，不按最新选择。epoch5权重SHA256：44=`18ee0c0f2f3b41f107752b2d160c9c5154bc70b3d8366e5e04a7ba9df8e64aa2`，45=`ec5de2aec77e0783c340207ac51f4ef85f1af7ae5dc5c506170420583efd2796`，46=`ee2915d28a6b8b933cb51fef7682c4d467fe6b3c2651466d4db761b9704e11da`。入口已改为这三个精确路径，仍执行身份与归一化核验。

RSVQA V1 `rsvqa_v1_norm_fixed_5ep_b4a8_seed44_20260929`报告确认五轮、batch4/累积8、1864963参数，训练提交`1ae3d1362dddd9d9ec02074eb9bb45c24325e03e`、上述相同版本、训练10982.6985秒、报告峰值12892518912bytes。既有Test10004题/100图、OA85.0360/AA86.0812评分复核通过。RSVQA LoRA `rsvqa_lr_lora_full_model_attention_r8_b4a8_seed44_20260929`报告确认三轮/r8 alpha16/7077888参数/batch4累积8/归一化False、训练12284.0502秒；既有Test OA87.0552/AA87.7162评分复核通过。该LoRA报告未提供训练commit、运行版本或峰值显存，不补造。此次未新运行五项GPU任务，用户重启后产物仍独立保存。

## 2026-10-01 五项Test串行首次预检失败（未启动GPU）

用户执行7461be1五项入口，在绑定原五轮PathVQA V1 seed44时因旧`train_report.json`不含`visual_prompt_mode`而停止。失败目录`/root/autodl-tmp/Qwen3-VL-modify-test/outputs/five_task_test_suite/precheck_failed_20261001_133024_919726`；目标产物`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_norm_fixed_5ep_seed44_20260926_2/checkpoints/epoch_5`。尚未执行三seed Test或RSVQA两项训练，无新Overall/分项；运行库版本未回传。属于预检schema兼容错误，不是checkpoint已证实错误或模型失败。

已核对最初五轮实现c270146：报告没有视觉mode/Av10 LR/optimizer group rates。此次修复仅兼容元数据：缺mode时要求报告与checkpoint均明确原V1 method且无消融，继续严格核对布局、参数、seed、五轮及归一化；分组LR优先原报告，其次原`train.log`，再按报告完整训练commit读取当时V1Trainer字面量，不用当前HEAD/默认值推定。证据缺失、冲突或配置不符仍停。CPU回归覆盖旧schema接受、错误Av10 LR拒绝及无LR证据拒绝；任务顺序、训练和生成协议不变。等待用户亲自重启入口。

## 2026-10-01 五项Test串行首次预检失败（未启动GPU）

用户执行7461be1五项入口，在绑定原五轮PathVQA V1 seed44时因旧`train_report.json`不含`visual_prompt_mode`而停止。失败目录`/root/autodl-tmp/Qwen3-VL-modify-test/outputs/five_task_test_suite/precheck_failed_20261001_133024_919726`；目标产物`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_norm_fixed_5ep_seed44_20260926_2/checkpoints/epoch_5`。尚未执行三seed Test或RSVQA两项训练，无新Overall/分项；运行库版本未回传。属于预检schema兼容错误，不是checkpoint已证实错误或模型失败。

已核对最初五轮实现c270146：报告没有视觉mode/Av10 LR/optimizer group rates。此次修复仅兼容元数据：缺mode时要求报告与checkpoint均明确原V1 method且无消融，继续严格核对布局、参数、seed、五轮及归一化；分组LR优先原报告，其次原`train.log`，再按报告完整训练commit读取当时V1Trainer字面量，不用当前HEAD/默认值推定。证据缺失、冲突或配置不符仍停。CPU回归覆盖旧schema接受、错误Av10 LR拒绝及无LR证据拒绝；任务顺序、训练和生成协议不变。等待用户亲自重启入口。

## 2026-09-30 PathVQA LoRA-r2 batch2 OOM及batch1重跑准备

- 失败实验：`pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_seed44`，PathVQA，model seed44/data seed42，标准全attention rank2/alpha4，batch2/累积16，计划五轮固定epoch5 Validation。用户回传训练在837/3075步（27%，耗时1:06:37）反向CUDA OOM：申请1.19 GiB，GPU总31.36 GiB、空闲337 MiB，进程31.02 GiB，PyTorch已分配27.84 GiB、保留未分配2.53 GiB。最后已记录epoch1.334；无完成的epoch5成绩，Overall及分项均缺失，不能作为性能结果。
- 用户确认失败运行是重启后的`_1`后缀。输出父目录`pathvqa/outputs/lora/`；精确日期及完整运行路径、实际执行提交与库版本未回传，不自行补造。对应本地准备代码提交65967a5，不等同已核实服务器执行提交。不能仅凭该日志判定泄漏、异常样本或碎片化。
- 用户授权唯一配置变更为microbatch1/累积32，等效batch32；新实验`pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44`，从头训练，独立目录，原产物保留。其余结构、初始化、学习率、优化器、归一化、五轮及固定epoch5协议不变。不额外加allocator配置或checkpointing。等效batch相同不保证随机性及等权microbatch目标下逐步轨迹完全相同。
- 状态：代码准备，尚未运行；GPU由用户执行，不自动关机、不自动重试。结果回传后补记精确路径、成绩、配对统计与成本。

## 2026-09-13 correction: private electrical evaluation denominator

The user, who authored the evaluator, confirmed that all methods automatically received credit for the same 18 samples with missing image-file associations. The previously recorded 70.06 / 70.88 / 71.91 percentages used all 972 samples, including these automatic credits; they are not accuracies over the 954 evaluated samples. Historical entries below are preserved.

- Corrected protocol: exclude those same 18 samples from both numerator and denominator. No model retraining or new inference was performed.
- electrical_static_prompt_p20_seed47_20260911: the reported rounded total corresponds to681/972; excluding automatic credits gives **663/954 = 69.4968553459%**, reported as **69.50%**.
- electrical_cocoop_style_p20_h160_seed47_20260911:689/972 becomes **671/954 = 70.3354297694%**, reported as **70.34%**.
- electrical_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed47_20260911_1:699/972 becomes **681/954 = 71.3836477987%**, reported as **71.38%**.
- These integer totals are reconstructed from the previously reported two-decimal scores with denominator972 and the user-confirmed scoring rule; raw per-sample files were not reread in this correction. Model seed47, data seed42, epoch3 checkpoints and output paths under the existing experiment roots remain unchanged.
- QDPT gains over Static and CoCoOp-style are **18/954*100 = 1.8867924528** and **10/954*100 = 1.0482180294** percentage points, reported as **1.89 / 1.05**.
- The user verified the electrical Full-Attention LoRA-r8 evaluator output as `rank8: score=70.96 evaluated=954`, with **677/954 = 70.9643605870%**, reported as **70.96%**. The historical70.69% and the tentative687/972 count came from a transposed or mixed-denominator record and are superseded by this direct954-sample result.
- QDPT exceeds Full-Attention LoRA-r8 by **4/954*100 = 0.4192872117** percentage points, reported as **0.42**. The corrected single-seed ordering on the954 valid samples is Static69.50 < CoCoOp-style70.34 < Full-Attention LoRA-r8 70.96 < QDPT71.38.
- No answer-type breakdown, paired analysis or new seed results were supplied.

## 2026-09-13 paper configuration clarification supplied by user

- Backbone: Qwen3-VL-4B-Instruct, approximately4.445B parameters,24 visual Transformer blocks at width1024 and36 language blocks at width2560. Original backbone parameters frozen; BF16; native AutoProcessor dynamic resolution with no method-specific fixed image resolution or visual-token cap; text maximum length2048.
- QDPT: AdamW betas0.9/0.999, epsilon1e-8, all weight decay0,3% linear warmup then linear decay, max gradient norm1.0, no gradient checkpointing;3 epochs, microbatch2 and accumulation16. Public multi-seed runs use44/45/46, data seed42; public single-run controls use44; private electrical runs retain47. Use epoch3, not validation-best epoch.
- Learning rates: P20 and A_t10 at0.3; S8 at3e-5; A_v10 and the question-guided generator, attention and output projection at1e-4. Paper groups S8 and A_v10 as18 static visual Prompt tokens with18,432 parameters. The other generator modules total7,709,952; P20+A_t10 total76,800; overall7,805,184. Implementation grouping S8=8,192 and A_v10+generator=7,720,192 is an equivalent accounting.
- Output head: LayerNorm at width768, biased768-to768 Linear, tanh-approximate GELU, biased768-to2560 Linear. Last-layer weight and bias initialized to zero; output added to A_t10. Visual read/Prompt site is before zero-index17, the18th block; LLM order is [P20; Visual; A_t+g(Z)10; Question].
- Full-Attention LoRA: rank8, alpha16, dropout0.05, no bias training or DoRA;24 visual layers qkv/proj and36 language layers q/k/v/o,192 Linear targets,7,077,888 trainable parameters. AdamW LR1e-4, weight decay0,3% warmup and linear decay, microbatch1 and accumulation32; same public seed, precision, epoch and checkpoint protocol.
- Static P20:51,200 parameters, LR0.3. CoCoOp-style P20/H160:873,120 parameters, Prompt/Meta-Net LR0.3/3e-4. Architecture/hyperparameters selected on PathVQA Validation and fixed for final multi-seed and cross-dataset runs. Generation length and decoding arguments remain to be documented.

Last updated: 2026-08-31

This file is the persistent source of truth for completed experiments. Results are recorded from official SLAKE evaluation output or diagnostics supplied during development. Unless noted otherwise, SLAKE evaluation contains 2,094 test questions, uses all languages, and reports percentages.

## Recording Rules

- Record every completed experiment, including failed runs and negative results.
- Record the exact experiment name, seed, architecture/loss change, Overall score, and available breakdowns.
- Do not overwrite historical rows. Add corrections with an explanation.
- Multi-seed summaries use the sample standard deviation.
- A result without an exact log or official score must be marked approximate or unresolved.
- Update this file in the same change that adds or completes an experiment, then commit and push it.

## Current Snapshot

- Current PathVQA matched comparison: frozen Base **34.77**, minimal last8-layer MMRL + Relation0.05 seed44 **49.41**, and last8-layer Visual Attention LoRA-r128 seed44 **53.85**. The scope-matched LoRA lead is **4.44** points; all24-layer LoRA remains a broader upper bound at **55.45**.
- Strongest overall result: static Prompt Tuning, seed44, **74.40** with only 51,200 trainable parameters.
- Strongest MMRL single run: 128-slot Attention Pooling + shared CA + same-initialized layer MLPs + Relation 0.05, seed44, **73.93**.
- Final Mean Pooling MMRL across seeds44-47: **72.98 +/- 0.49**.
- 128-slot Attention Pooling MMRL across seeds44-47: **72.94 +/- 0.66**.
- Mean Pooling and 128-slot Attention Pooling are statistically tied on SLAKE; Mean Pooling is simpler and less variable.
- The current naive parameter-matched Concat-MLP replacement scores **69.25**, but its joint normalization is confounded by Query/Memory scale mismatch. A separately normalized Concat-MLP is pending before claiming CA is irreplaceable.
- A second dataset is required before making general claims about Pooling, Relation, or Prompt Tuning.

## Current MMRL Definition

The current clean MMRL candidate is:

```text
Shared low-dimensional latent table S
  -> 8 same-initialized but independently optimized layer MLPs
  -> layer-specific base prompts Q

Visual Mean Pooling + Text Mean Pooling
  -> K/V memory

Shared residual Cross-Attention(Q, K, V)
  -> 40 sample-conditioned prompts per selected ViT layer
  -> replacement/refresh injection into ViT layers 17-24
```

Default training configuration: seed varies, data seed42, 3 Stage-3 epochs, effective batch32, Relation weight0.05, open/full CE training gate.

## Formal Multi-Seed Results

### Pooling Comparison

| Method | Seed44 | Seed45 | Seed46 | Seed47 | Mean +/- SD |
|---|---:|---:|---:|---:|---:|
| 128-slot Attention Pooling + Relation | 73.93 | 72.64 | 72.54 | 72.64 | 72.94 +/- 0.66 |
| Mean Pooling + Relation | 72.97 | 73.26 | 73.40 | 72.30 | 72.98 +/- 0.49 |

Conclusion: the mean difference is only +0.04 for Mean Pooling. The learned 128-slot pooling does not provide a stable SLAKE gain.

### Full-CE Relation Weighting

| Relation weighting | Seed44 | Seed45 | Seed46 | Seed47 | Mean +/- SD |
|---|---:|---:|---:|---:|---:|
| Uniform | 73.93 | 72.64 | 72.54 | 72.64 | 72.94 +/- 0.66 |
| Alpha-weighted | - | 72.73 | 72.11 | 73.02 | 72.62 +/- 0.46 over 3 seeds |

Conclusion: alpha-weighting did not improve the multi-seed mean.

### Gate Strategy

| Gate strategy | Seed44 | Seed45 | Seed46 | Seed47 | Mean +/- SD |
|---|---:|---:|---:|---:|---:|
| Hard Concrete | 72.59 | 71.30 | 73.50 | 73.45 | 72.71 +/- 1.03 |
| Alpha probability | 73.59 | 72.92 | 73.02 | 72.16 | 72.92 +/- 0.59 |

Conclusion: alpha probability reduced variance but did not materially improve the mean.

## Cross-Attention Delta Scale

### Seed44

| Scale | Overall | Delta | KVQA | VQA | CLOSED | OPEN | EN | ZH |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 45.32 | -28.08 | 34.83 | 46.85 | 54.90 | 38.95 | 53.44 | 36.98 |
| 0.5 | 72.68 | -0.72 | 55.81 | 75.15 | 80.74 | 67.33 | 75.21 | 70.09 |
| 1.0 | 73.40 | +0.00 | 56.55 | 75.86 | 80.26 | 68.84 | 76.06 | 70.67 |

### Seed45

| Scale | Overall | Delta | KVQA | VQA | CLOSED | OPEN | EN | ZH |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 45.46 | -26.65 | 35.58 | 46.91 | 55.14 | 39.03 | 53.44 | 37.27 |
| 0.5 | 71.20 | -0.91 | 53.56 | 73.78 | 81.22 | 64.55 | 75.78 | 66.51 |
| 1.0 | 72.11 | +0.00 | 55.43 | 74.55 | 82.66 | 65.10 | 76.44 | 67.67 |

Conclusion: the learned CA delta is essential; removing it loses about 27 points. Half scale retains most but not all performance.

## Query-Generator Swap

| Composition | Overall | Recipient delta | KVQA | VQA | CLOSED | OPEN | EN | ZH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q44 + Rest44 | 73.40 | +0.00 | 56.55 | 75.86 | 80.26 | 68.84 | 76.06 | 70.67 |
| Q45 + Rest45 | 72.11 | +0.00 | 55.43 | 74.55 | 82.66 | 65.10 | 76.44 | 67.67 |
| Q44 + Rest45 | 53.39 | -18.72 | 41.20 | 55.17 | 58.37 | 50.08 | 62.58 | 43.95 |
| Q45 + Rest44 | 53.77 | -19.63 | 41.57 | 55.56 | 56.82 | 51.75 | 64.75 | 42.50 |

Conclusion: the query generator and recipient parameters co-adapt strongly and cannot be swapped independently.

## Architecture Experiments

| Experiment | Seed | Overall | Status / conclusion |
|---|---:|---:|---|
| `slake_mmrl_layer_mlp_full_ca_relation0050_repro3_seed44_20260817_1` | 44 | 73.40 | Historical Layer-MLP full-CA baseline |
| Layer-MLP full-CA counterpart | 45 | 72.11 | Historical seed45 counterpart |
| `slake_mmrl_layer_mlp_same_init_relation0050_seed44_20260819` | 44 | 73.93 | Same-origin MLP initialization; strongest MMRL single run |
| `slake_mmrl_layer_mlp_deepstack_relation0050_seed44_20260819` | 44 | 68.53 | DeepStack residual failed; delta/original ratio reached about0.22 late |
| `slake_mmrl_layer_mlp_cross_relation0010_relation0050_seed44_20260819` | 44 | 68.29 | Mixed old Relation + Cross-Relation 0.01 failed |
| `slake_mmrl_layer_mlp_current_control_relation0050_seed44_20260819` | 44 | 71.87 | Code-state control; exposed training trajectory instability |
| `slake_mmrl_layer_mlp_same_init_cross_relation_only0050_seed44_20260819` | 44 | 72.68 | Cross-Relation only; below 73.93 reference |
| `slake_mmrl_layer_mlp_same_init_reverse_assignment_relation0050_seed44_20260819` | 44 | 70.96 | Reverse assignment attention failed |
| `slake_mmrl_layer_mlp_same_init_dynamic_query_static_kv_relation0050_seed44_20260820` | 44 | 61.70 | Dynamic serial query; initialization scale was invalid |
| `slake_mmrl_layer_mlp_same_init_dynamic_query_zerogate_static_kv_relation0050_seed44_20260820` | 44 | 67.38 | Zero-gated repair improved but remained poor |
| `slake_mmrl_layer_mlp_same_init_pooled_query_zerogate_static_kv_relation0050_seed44_20260820` | 44 | 65.66 | Pooled query attention was nearly uniform |
| `slake_mmrl_layer_mlp_same_init_dynamic_query_competitive_visual_zerogate_static_kv_relation0050_seed44_20260820` | 44 | 67.19 | Competitive visual assignment remained nearly uniform |
| `slake_mmrl_layer_mlp_same_init_dynamic_query_dual_softmax_visual_zerogate_static_kv_relation0050_seed44_20260820` | 44 | 67.57 | Dual-softmax repair did not recover baseline |

### Detailed Relation / Assignment Results

| Experiment | Overall | CLOSED | OPEN | KVQA | VQA | EN | ZH |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current control | 71.87 | 79.55 | 66.77 | 52.43 | 74.71 | 74.27 | 69.41 |
| Cross-Relation only | 72.68 | 78.59 | 68.76 | 54.68 | 75.31 | 75.31 | 69.99 |
| Reverse assignment | 70.96 | 77.87 | 66.38 | 52.06 | 73.73 | 74.27 | 67.57 |

Reverse-assignment diagnostics: normalized entropy about0.990, indicating diffuse assignment; slot mass became imbalanced despite high entropy.

## Gate and Reproducibility Experiments

| Experiment | Seed | Overall | Notes |
|---|---:|---:|---|
| Same-init original run | 44 | 73.93 | Stage-1 hidden pooling delta0.7061 |
| Same-init repro4 | 44 | 69.29 | Same nominal seed/config; Stage-1 hidden pooling delta0.2922 |
| No gate (`G=1`) | 44 | 71.97 | Gate ablated; changed optimization trajectory |
| Gated rerun | 44 | 73.07 | `G_mean` about0.988; confirms rerun variability |
| Mislaunched ordinary Layer-MLP run | 44 | 73.69 | Output name lacked `alpha_prob`; not valid as alpha experiment |

Conclusion: nominally decoupled gate and Relation components alter shared optimization trajectories. Same seed/config was not perfectly reproducible in older code states, so later formal results use explicit open/full-CE configuration and multi-seed reporting.

## Final SLAKE Ablations

### Attention-Pooling Configuration

| Experiment | Seed | Overall | CLOSED | OPEN | KVQA | VQA | EN | ZH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No Relation | 44 | 72.83 | 79.07 | 68.68 | 54.31 | 75.53 | 75.40 | 70.18 |
| No Relation | 45 | 72.92 | 81.58 | 67.17 | 53.56 | 75.75 | 75.21 | 70.57 |
| Independent MLP initialization | 44 | 72.68 | 80.98 | 67.17 | 54.31 | 75.37 | 75.59 | 69.70 |
| Independent MLP initialization | 45 | 72.83 | 82.06 | 66.69 | 53.56 | 75.64 | 75.02 | 70.57 |
| Static query / no dynamic fusion | 45 | 56.69 | 63.76 | 51.99 | 40.82 | 59.00 | 64.66 | 48.50 |

Two-seed summaries: No Relation **72.88 +/- 0.06**; independent initialization **72.76 +/- 0.11**. The static-query collapse proves that sample-conditioned fusion is necessary.

### Mean-Pooling Configuration

| Experiment | Seed | Overall | CLOSED | OPEN | KVQA | VQA | EN | ZH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean Pooling + Relation | 44 | 72.97 | - | - | - | - | - | - |
| Mean Pooling + Relation | 45 | 73.26 | 82.78 | 66.93 | 52.81 | 76.25 | 75.12 | 71.35 |
| Mean Pooling + Relation | 46 | 73.40 | 82.42 | 67.41 | 53.56 | 76.30 | 75.49 | 71.25 |
| Mean Pooling + Relation | 47 | 72.30 | 79.67 | 67.41 | 55.81 | 74.71 | 75.21 | 69.31 |
| Mean Pooling, no Relation | 45 | 73.30 | 81.46 | 67.89 | 52.43 | 76.35 | 76.34 | 70.18 |
| Mean Pooling, independent initialization | 45 | 72.59 | 81.58 | 66.61 | 55.81 | 75.04 | 75.49 | 69.60 |

Conclusion: Relation has no visible Overall gain on Mean Pooling at seed45 (+0.04 when removed). Same initialization improves Overall by0.67 at seed45, although KVQA moves in the opposite direction.

## Pooling Redesign Attempts

| Experiment | Seed | Overall | Key diagnostics / conclusion |
|---|---:|---:|---|
| Text-guided visual slots8, selection-only | 45 | 73.16 | Attention entropy0.964; slot pair cosine0.985; soft slot collapse |
| Text-guided standard residual CA slots8 + Relation | 45 | 71.11 | Entropy0.898; slot cosine0.476; slots became diverse but accuracy fell |
| Text-guided standard residual CA slots8, no Relation | 45 | 71.49 | Relation removal recovered only0.38 |
| Balanced text/visual fusion slots8 + Relation | 45 | 70.49 | Entropy0.982; slot cosine0.996; equal fusion collapsed slots again |

Conclusion: under current CE supervision, more elaborate learned pooling either remains diffuse or becomes diverse without improving task accuracy.

## Fusion Replacement

| Fusion | Seed | Overall | CLOSED | OPEN | KVQA | VQA | EN | ZH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shared CA + Mean Pooling | 45 | 73.26 | 82.78 | 66.93 | 52.81 | 76.25 | 75.12 | 71.35 |
| Naive equal-parameter Concat-MLP + Mean Pooling | 45 | 69.25 | 76.79 | 64.23 | 52.81 | 71.65 | 73.52 | 64.86 |

Concat-MLP audit:

- Fusion parameters: 4,202,496, exactly matching CA.
- Total MMRL parameters: 20,506,624.
- CE decreased normally and gradients were active; this was not a dead module.
- Query norm was about0.67 while visual/text memory norms were about32/26.
- The implementation used one joint `LayerNorm(3D)`, whereas CA separately normalizes Q and memory.
- Therefore the 4.01-point gap currently proves naive concatenation is poor, but does not yet isolate attention from normalization. The fair follow-up is `Concat([LN(Q), LN(V), LN(T)]) -> MLP`, which preserves the exact parameter budget.

## Static Prompt Tuning Baseline

Experiment: `slake_prompt_tuning_len20_seed44_20260825_1`

| Seed | Overall | CLOSED | OPEN | KVQA | VQA | EN | ZH |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 44 | 74.40 | 80.62 | 70.27 | 62.55 | 76.14 | 75.40 | 73.38 |

Training audit:

- Prompt length20, LLM hidden size2,560.
- Exactly 51,200 trainable parameters.
- 3 epochs, seed44, data seed42, learning rate0.3.
- Runtime4,320 seconds; train loss3.723.
- About924 optimization steps, matching the MMRL three-epoch schedule.
- No known train/test leakage; treat the result as valid unless a later audit contradicts it.

Interpretation: Prompt Tuning matches MMRL on VQA but gains heavily on KVQA and OPEN questions. It directly conditions the LLM's knowledge and answer space, while MMRL primarily specializes the visual path. This is now the strongest SLAKE baseline and must be included in future comparisons.

## PathVQA Results

### 2026-08-26 - pathvqa_mmrl_layer_mlp_same_init_full_ce_uniform_relation0050_seed44_20260826

- Commit/config: PathVQA MMRL pipeline at commit `bc84ee3`; 128-slot Attention Pooling, shared Cross-Attention, same-initialized layer MLPs, 40 Rep tokens in visual layers17-24, `open_full_ce`, uniform Relation weight0.05.
- Dataset and split: PathVQA official test, all6,719 questions, 858 image clusters; train contains19,654 samples.
- Seed / data seed: 44 / 42.
- Controlled change: first formal transfer of the frozen-LLM MMRL method from SLAKE to PathVQA.
- Overall: **47.30**; image-clustered 95% bootstrap CI **[46.08, 48.49]**.
- Yes/No / Free-form: **82.57 / 11.97**.
- Per question type: how10.79, other0.00, what6.82, when0.00, where46.40, why0.00, yes/no82.57; Free-form question-type macro10.67.
- Stage-3 trainable MMRL parameters:20,998,400; compact checkpoint stores24,288,513 parameters including the trained Stage-1 Gate path.
- Evaluation timing: TTFT mean0.0577s, TPOT0.02095s/token,47.74 decode tokens/s, request mean0.1103s.
- Diagnostics: 1,845 steps, 8 windows, no malformed rows; CE mean0.8668 and first/last windows1.5247/0.7966; Cross-Attention grad norm mean0.7225; `delta_to_org_ratio`0.6176; Cross-Attention delta/base ratio6.781; text/visual pooling grad norms0.4438/0.1285; scaled Relation loss0.001577; `G=1` throughout Stage3 as required by `open_full_ce`.
- Conclusion: training and gradient flow were active, but performance is sharply split between Yes/No and open answers. The result is poor as an absolute score, yet attribution is deferred until the matched Visual LoRA-r128 and frozen Base evaluations finish; if all three have low Free-form accuracy, the bottleneck is likely the frozen LLM/answer-space interface rather than an MMRL-only failure.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/mmrl/pathvqa_mmrl_layer_mlp_same_init_full_ce_uniform_relation0050_seed44_20260826`.

### 2026-08-26 - pathvqa_lora_visual_all_attention_r128_seed44_20260826

- Commit/config: commit `bc84ee3`; LoRA on `qkv/proj` Attention linears in all24 visual layers, rank128, alpha256, dropout0.05; visual MLP and full LLM frozen.
- Dataset and split: PathVQA official train19,654; checkpoint selection on validation6,259; one final evaluation on test6,719 with858 image clusters.
- Seed / data seed: 44 / 42.
- Controlled change: standard visual-only Attention LoRA baseline against frozen-LLM MMRL; no language-layer LoRA.
- Validation Overall by epoch: **48.94, 54.91, 55.70**; earliest-best selection chose epoch3. Validation Yes/No by epoch:81.98,86.69,85.82; Free-form:15.99,23.23,25.65.
- Test Overall: **55.45**; image-clustered 95% bootstrap CI **[53.99, 56.99]**.
- Test Yes/No / Free-form: **86.29 / 24.58**.
- Per question type: how5.76, other5.56, what20.50, when0.00, where58.93, why0.00, yes/no86.29; Free-form question-type macro15.12.
- Trainable parameters:18,874,368 of4,456,690,176 total, ratio0.4235%.
- Training: 3 epochs, LR1e-4, micro-batch1, gradient accumulation32; runtime9,882.8s, loss0.7361.
- Evaluation timing: TTFT mean0.0523s, TPOT0.01991s/token,50.23 decode tokens/s, request mean0.1025s.
- Conclusion: LoRA exceeds MMRL by8.16 Overall,3.72 Yes/No, and12.60 Free-form points, so visual specialization is learnable and MMRL transfers poorly relative to this standard baseline. Absolute performance remains low and epoch3 was still improving, but no rank/MLP/epoch expansion is scheduled before the frozen Base result establishes the real gain over the original model.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_visual_all_attention_r128_seed44_20260826`; selected checkpoint `checkpoints/epoch_3`.

Correction (2026-08-26): the intended scope-matched LoRA baseline is Attention LoRA-r128 on visual layers17-24, because MMRL also modifies only those last8 visual layers. This completed LoRA run targets all24 visual layers and must therefore be treated as a broader-scope upper-bound baseline, not as evidence that LoRA is intrinsically8.16 points better under matched adaptation scope. A last8-layer PathVQA LoRA-r128 run is required for the formal comparison.

### 2026-08-26 - pathvqa_base_20260826

- Commit/config: commit `bc84ee3`; frozen original `/root/autodl-tmp/model`, no checkpoint and no training; generation/evaluation settings exactly match MMRL and LoRA.
- Dataset and split: PathVQA official test, all6,719 questions and858 image clusters.
- Seed: not applicable; deterministic greedy decoding with temperature0.0.
- Controlled change: unadapted Base control for the first PathVQA method comparison.
- Overall: **34.77**; image-clustered 95% bootstrap CI **[33.79, 35.81]**.
- Yes/No / Free-form: **67.34 / 2.14**.
- Per question type: how2.16, other0.00, what1.35, when0.00, where7.42, why0.00, yes/no67.34; Free-form question-type macro1.82.
- Evaluation timing: TTFT mean0.0484s, TPOT0.02166s/token,46.18 decode tokens/s, request mean0.1171s.
- Three-way deltas: MMRL versus Base is **+12.53 Overall, +15.23 Yes/No, +9.83 Free-form**; LoRA versus Base is **+20.69 Overall, +18.95 Yes/No, +22.43 Free-form**; LoRA versus MMRL is **+8.16 Overall**.
- Conclusion: PathVQA is genuinely difficult for the original model, especially under normalized exact-match for open answers. MMRL is not a failed or dead adaptation: it delivers a large gain over Base. However, standard visual-only LoRA learns the task substantially better, especially on Free-form answers, so the current MMRL cannot claim superior effectiveness on the primary dataset. Qualitative Base outputs also show plausible pathology phrases that may be semantically related but fail the single-reference exact match; semantic scoring or a blinded error sample should supplement, not replace, the official metric.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/base/pathvqa_base_20260826`.

### 2026-08-27 - pathvqa_lora_visual_last8_attention_r128_seed44_20260826

- Commit/config: commit `96f0550`; LoRA-r128 on visual Attention `qkv/proj` in layers17-24 only (0-based16-23), alpha256, dropout0.05; visual MLP and LLM frozen.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed: 44 / 42.
- Controlled change: scope-matched visual-only LoRA baseline using exactly the same last8 visual layers affected by MMRL.
- Validation Overall by epoch: **49.5606, 52.8998, 53.8904**; epoch3 selected.
- Test Overall: **53.8473**; image-clustered 95% bootstrap CI **[52.3630, 55.4189]**.
- Yes/No / Free-form: **84.2356 / 23.4138**.
- Per question type: how5.7554, other5.5556, what18.7523, when0.0000, where61.0209, why0.0000, yes/no84.2356; Free-form question-type macro15.1807.
- Trainable parameters: **6,291,456**; target audit selected0-based layers16-23 and exactly16 `qkv/proj` modules.
- Training: 3 epochs, LR1e-4, micro-batch1, gradient accumulation32; runtime8,772.4s; train loss0.7768.
- Conclusion: last8 LoRA retains most of the all24-layer LoRA result:53.85 versus55.45, only1.60 points lower while using one-third as many LoRA parameters. It is the valid scope-matched visual-only baseline.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_visual_last8_attention_r128_seed44_20260826`; selected checkpoint `checkpoints/epoch_3`.

### 2026-08-27 - pathvqa_mmrl_minimal_shared_s_mean_relation0_seed44_20260826

- Commit/config: commit `96f0550`; 40x1024 shared full-dimensional `S` directly enters one shared8-head residual Cross-Attention; Mean Pooling supplies one visual and one text memory token; no layer MLP projectors; layer embeddings retained; insertion into visual layers17-24; `open_full_ce`; Relation0.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed: 44 / 42.
- Controlled change: minimal MMRL architecture and Relation-off half of an exact shared-Stage1 comparison.
- Validation Overall by epoch: **46.2853, 46.8605, 46.6049**; epoch2 selected.
- Test Overall: **46.8373**; image-clustered 95% bootstrap CI **[45.5662, 48.2917]**.
- Yes/No / Free-form: **79.1196 / 14.5070**.
- Yes/No class audit:1,816 `yes` questions at69.1079% and1,546 `no` questions at90.8797%; without Relation the model remains strongly biased toward `no`.
- Per question type: how8.6331, other0.0000, what10.4706, when0.0000, where43.6195, why0.0000, yes/no79.1196; Free-form question-type macro10.4539.
- Trainable MMRL parameters: **7,927,808** exactly: shared S40,960; layer embeddings8,192; projectors0; visual Mean Pooling1,051,648; text Mean Pooling2,624,512; shared CA4,202,496.
- Stage3 runtime/loss:6,616s /0.8948.
- Diagnostics:1,845 steps,8 windows, no malformed rows; CE mean0.8919; CA grad norm0.7160; `delta_to_org_ratio`0.6680; CA delta/base ratio5.5979; text/visual pooling grad norms0.8021/0.2468; Relation loss exactly0.
- Conclusion: the minimal architecture remains a real specialist at+12.07 points over Base, but without Relation it does not exceed the earlier20.998M-parameter MMRL result.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/mmrl/pathvqa_mmrl_minimal_shared_s_mean_relation0_seed44_20260826`; selected checkpoint `checkpoints/stage3_epoch_2`.

### 2026-08-27 - pathvqa_mmrl_minimal_shared_s_mean_relation0050_seed44_20260826

- Commit/config: identical to the preceding minimal MMRL except uniform Relation weight0.05. It strictly reloads the same Stage1 checkpoint and untouched initial MMRL state with SHA-256 `a2cef33f65e3e837e99a0d188fd4186612f331d491b782f31314a5aa1bc1a093`.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed: 44 / 42.
- Controlled change: Relation0.05 versus0 under an exact shared-Stage1, matched-initialization comparison.
- Validation Overall by epoch: **45.4545, 49.5447, 48.7618**; epoch2 selected.
- Test Overall: **49.4121**; image-clustered 95% bootstrap CI **[48.1175, 50.7317]**.
- Yes/No / Free-form: **82.5996 / 16.1752**.
- Yes/No class audit:1,816 `yes` questions at79.6806% and1,546 `no` questions at86.0285%. Relative to the paired Relation0 run, Relation0.05 changes `yes` by+10.5727 and `no` by-4.8512 points, trading a modest loss on `no` for a much larger recovery on `yes`.
- Per question type: how9.3525, other0.0000, what11.2003, when0.0000, where51.7401, why0.0000, yes/no82.5996; Free-form question-type macro12.0488.
- Trainable MMRL parameters: **7,927,808**; parameter audit passed exactly.
- Stage3 runtime/loss:6,617s /0.8953.
- Diagnostics:1,845 steps,8 windows, no malformed rows; CE mean0.8915; CA grad norm0.6972; `delta_to_org_ratio`0.6873; CA delta/base ratio5.4629; text/visual pooling grad norms0.7683/0.2474; scaled Relation loss0.001819.
- Paired Relation effect: **+2.5748 Overall**, +3.4801 Yes/No, +1.6682 Free-form. Discordant correctness counts are284 Relation0-only versus457 Relation0.05-only (`McNemar p=2.20e-10`); image-clustered bootstrap 95% CI for the Overall difference is **[+1.7217, +3.4544]**.
- Matched LoRA comparison: last8 LoRA is+4.4352 Overall, +1.6359 Yes/No, and+7.2386 Free-form; clustered bootstrap 95% CI for its Overall lead is **[+3.3462, +5.5093]**.
- Conclusion: Relation now has a clear positive PathVQA effect under a clean controlled comparison, not a Gate/Stage1 trajectory confound. The minimal MMRL also improves over the earlier47.30 MMRL while cutting Stage3 MMRL parameters from20.998M to7.928M, although epoch-selection and architecture both changed, so that cross-run gain is descriptive rather than a pure ablation. Last8 LoRA remains stronger, primarily on Free-form answers.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/mmrl/pathvqa_mmrl_minimal_shared_s_mean_relation0050_seed44_20260826`; selected checkpoint `checkpoints/stage3_epoch_2`.

### 2026-08-27 - pathvqa_mmrl_minimal_shared_s_mean_grid5x8_relation0050_seed44_20260827

- Commit/config: commit `7b7bc44`; identical to the minimal shared-S Mean-Pooling MMRL + Relation0.05 run except that the 40 Rep Tokens use fixed cell-center RoPE coordinates on a 5x8 image grid instead of sharing the origin.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed: 44 / 42.
- Controlled change: Rep Token RoPE positions only; fixed coordinates, no learnable position parameters, and the same Stage1 checkpoint SHA-256 `a2cef33f65e3e837e99a0d188fd4186612f331d491b782f31314a5aa1bc1a093`.
- Validation Overall by epoch: **46.52, 45.90, 47.26**; epoch3 selected.
- Test Overall: **47.67**.
- Yes/No / Free-form: **81.02 / 14.27**.
- Trainable MMRL parameters: **7,927,808** exactly; unchanged from the origin-position control.
- Stage3 runtime/loss:6,608s /0.9042.
- Position audit: `grid_5x8`,40 slots and40 unique positions per sequence; the sampled first sequence spans `[2,1]` to `[18,28]`.
- Diagnostics:1,845 steps,8 windows, no malformed rows; CE mean0.9012; CA grad norm0.7757; `delta_to_org_ratio`0.6597; CA delta/base ratio5.8809; text/visual pooling grad norms0.8550/0.2431; scaled Relation loss0.001710.
- Matched effect versus origin-position Relation0.05: **-1.74 Overall, -1.58 Yes/No, and -1.91 Free-form**.
- Conclusion: fixed spatial RoPE is active and optimization remains healthy, but it consistently harms both answer categories. The shared Rep Tokens are semantic prompts rather than tokens aligned to fixed image patches; forcing distinct spatial phases introduces a false correspondence and breaks their useful shared-origin symmetry. Reject this direction and do not add learnable coordinates without a new token-to-region alignment mechanism.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/mmrl/pathvqa_mmrl_minimal_shared_s_mean_grid5x8_relation0050_seed44_20260827`; selected checkpoint `checkpoints/stage3_epoch_3`.

### 2026-08-27 - pathvqa_prompt_tuning_len20_seed44_20260827

- Commit/config: commit `722a65f`; classic static Prompt Tuning with20 learned prefix embeddings of width2,560; the complete Qwen3-VL backbone is frozen.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed: 44 / 42.
- Controlled change: formal frozen-backbone static Prompt Tuning baseline using the same PathVQA templates, evaluator, generation settings, and validation-selected test protocol as MMRL and LoRA.
- Validation Overall by epoch: **52.71, 52.76, 54.87**; epoch3 selected.
- Test Overall: **55.8268**; image-clustered 95% bootstrap CI **[54.4524, 57.1496]**.
- Yes/No / Free-form: **90.3331 / 21.2690**.
- Per question type: how7.9137, other22.2222, what16.4903, when0.0000, where57.3086, why0.0000, yes/no90.3331; Free-form question-type macro17.3225.
- Yes/No class audit:1,816 `yes` questions at91.2996% and1,546 `no` questions at89.1979%; the aggregate gain is not a one-class collapse.
- Trainable parameters: **51,200** exactly (`20 x 2,560`), versus7.928M for minimal MMRL and6.291M for last8 Attention LoRA-r128.
- Training:3 epochs, LR0.3, micro-batch2, gradient accumulation16; runtime5,969.6s; reported train loss12.0592.
- Evaluation timing: TTFT mean0.0474s, weighted TPOT0.01959s/token,51.05 decode tokens/s, request mean0.0989s.
- Deltas versus Base: **+21.0568 Overall, +22.9931 Yes/No, +19.1290 Free-form**.
- Deltas versus minimal MMRL+Relation0.05: **+6.4147 Overall, +7.7335 Yes/No, +5.0938 Free-form**.
- Deltas versus last8 Attention LoRA-r128: **+1.9795 Overall, +6.0975 Yes/No, but -2.1448 Free-form**.
- Conclusion: static Prompt Tuning is the current best PathVQA Overall result and demonstrates that the dominant adaptation bottleneck is the frozen LLM context/interface, not only internal ViT specialization. Contrary to the initial prediction, its largest advantage over LoRA is binary-answer calibration; LoRA remains stronger on Free-form. A dynamic multimodal Prompt should therefore be judged on whether it preserves the static prompt's balanced Yes/No performance while recovering the Free-form gap, not merely on aggregate Overall.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/prompt_tuning/pathvqa_prompt_tuning_len20_seed44_20260827`; selected checkpoint `checkpoints/epoch_3`.

### 2026-08-27 - pathvqa_mmrl_minimal_shared_s_mean_prompt20_relation0050_seed44_20260827

- Commit/config: commits `d057bf3` through `acf809a`; jointly trains the exact7,927,808-parameter minimal shared-S Mean-Pooling MMRL with Relation0.05 and a20-token static Soft Prompt. MMRL LR6e-5 retains fixed warmup plus epoch decay; Prompt LR0.3 uses3% warmup plus linear decay. The Prompt prefix is excluded from `mmrl_gating_mask`, so MMRL text pooling sees only the original question context.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed:44 /42. The MMRL branch reloads the same Stage1 checkpoint used by the minimal controls; the Prompt uses seed44 token-embedding initialization.
- Controlled change: decisive complementarity test adding the independently strong static Prompt20 LLM-context interface to minimal MMRL+Relation0.05 while freezing the vision backbone and LLM weights.
- Validation-selected epoch: epoch3, validation Overall **55.3763**.
- Test Overall: **55.7523**; image-clustered95% bootstrap CI **[54.4270, 57.1364]**.
- Yes/No / Free-form: **88.9352 / 22.5201**.
- Per question type: how12.2302, other27.7778, what17.5848, when0.0000, where58.4687, why0.0000, yes/no88.9352; Free-form question-type macro19.3436.
- Trainable parameters: MMRL7,927,808 + Prompt51,200 = **7,979,008**. The compact checkpoint contains11,269,121 parameters because it additionally serializes frozen Stage1 delta modules.
- Training:3 epochs,1,845 optimizer steps, runtime6,747s, reported train loss0.7651.
- Diagnostics:8 windows, no malformed lines; CE mean0.7547; total MMRL grad norm0.1592; Prompt grad norm0.00894; CA grad norm0.0967; scaled Relation0.000200; `delta_to_org_ratio`0.1634; CA delta/base ratio20.121; Prompt norm grows from214.02 to663.34. Both branches are active, so the tie is not caused by a dead branch.
- Paired behavior versus Static Prompt: predictions are textually identical on4,460/6,719 questions (66.38%), but correctness changes on709 questions. The combination preserves3,394 jointly correct answers, breaks357 Prompt-correct answers, and fixes352 Prompt-wrong answers. By type, Yes/No has173 broken versus126 fixed, while Free-form has184 broken versus226 fixed. A Prompt-or-combination oracle reaches61.07 Overall, showing latent sample-level complementarity that the always-on joint model cannot arbitrate.
- Versus Static Prompt20: **-0.0745 Overall, -1.3979 Yes/No, +1.2511 Free-form**. Versus minimal MMRL+Relation0.05: **+6.3402 Overall, +6.3356 Yes/No, +6.3449 Free-form**. Versus last8 Visual LoRA: **+1.9050 Overall, +4.6996 Yes/No, -0.8937 Free-form**.
- Evaluation timing: TTFT mean0.06061s, weighted TPOT0.02364s/token,42.30 decode tokens/s, request mean0.11123s.
- Conclusion: the combination is statistically and practically tied with Static Prompt alone and fails the pre-registered success condition because Free-form22.52 remains below last8 LoRA23.41. This is not branch death or a trivial no-op: MMRL shifts capacity from binary calibration toward a different set of Free-form answers, but the shared CE objective provides no sample-wise authority/routing mechanism, so fixes and regressions cancel. The dominant PathVQA bottleneck is the LLM context interface; do not spend more budget on an always-on combination of the current internal-ViT MMRL with static Prompt Tuning.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/mmrl/pathvqa_mmrl_minimal_shared_s_mean_prompt20_relation0050_seed44_20260827`; selected checkpoint `checkpoints/stage3_epoch_3`.

### 2026-08-28 - pathvqa_dynamic_prompt_mean_ca256_len20_seed44_20260827

- Commit/config: commit `619787d`; frozen Qwen3-VL backbone with 20 jointly trained 2,560-dimensional Static Prompt tokens. The same tokens act as 20 Cross-Attention queries over two sample-conditioned memory tokens: Mean-Pooled image tokens and Mean-Pooled question-only text tokens. The 256-dimensional 8-head CA returns a zero-initialized residual to the same 20-token LLM prefix. No pretrained Prompt checkpoint, Stage1, Gate, or Relation is used.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed: 44 / 42.
- Controlled change: replace Static Prompt20 with an equally long jointly trained dynamic multimodal Prompt. The backbone, question template, answer exclusion, generation settings, validation selection, and official normalized exact-match evaluator remain matched to the Static Prompt baseline.
- Validation Overall by epoch: **52.8040, 54.9609, 55.7278**; epoch3 selected.
- Test Overall: **56.5412**; image-clustered95% bootstrap CI for the model score **[55.2460, 57.8331]**.
- Yes/No / Free-form: **89.8275 / 23.2052**.
- Per question type: how9.3525, other38.8889, what17.5848, when0.0000, where64.0371, why4.5455, yes/no89.8275; Free-form question-type macro22.4015.
- Yes/No class audit:1,816 `yes` questions at93.7225% and1,546 `no` questions at85.2523%. Relative to Static Prompt, `yes` changes by+2.4229 and `no` by-3.9457 points, so the small aggregate Yes/No loss hides a calibration shift rather than uniform degradation.
- Trainable parameters: Static Prompt51,200 + Dynamic CA2,634,240 = **2,685,440**. The checkpoint file is10,745,909 bytes.
- Training:3 epochs, Prompt LR0.3, Dynamic CA LR3e-4, shared3% warmup and linear decay; runtime6,051.7s; reported train loss11.4899.
- Initialization audits: dynamic residual maximum absolute value is exactly0 at step0; memory has shape `(batch,2,2560)`; question-only text Memory has zero answer-token overlap.
- Diagnostics:93 rows over steps0-1,840. In epoch1/2/3 windows, normalized two-token attention entropy averages0.08931/0.000506/0.0000995, while visual attention mass averages0.46042/0.45076/0.443754. Over the final30 records, visual mass is0.443754 with std0.0000111 and entropy is0.0001008, indicating an almost fixed hard allocation of the160 query-head pairs between visual and text Memory. The Dynamic residual remains large and sample-varying in norm: epoch3 `delta/base` mean0.4748, range0.3420-0.6459. Dynamic grad norm remains approximately1.0 while Static Prompt grad norm declines to an epoch3 mean0.01849.
- Paired effect versus Static Prompt20: **+0.7144 Overall**, -0.5057 Yes/No, and **+1.9363 Free-form**. Dynamic-only/Static-only correct counts are375/327 Overall (`McNemar p=0.0760`),127/144 Yes/No (`p=0.3311`), and248/183 Free-form (`p=0.00202`). The image-clustered paired95% bootstrap CI for the Overall difference is **[-0.1021,+1.5520]**. Predictions are textually identical on4,393/6,719 questions (65.38%).
- Comparison to last8 Visual LoRA-r128: Dynamic Prompt is+2.6939 Overall and-0.2086 Free-form; it nearly closes LoRA's Free-form advantage while retaining much stronger binary accuracy.
- Evaluation timing: TTFT mean0.049734s, weighted TPOT0.019937s/token,50.157 decode tokens/s, request mean0.095868s.
- Conclusion: this is the strongest PathVQA seed44 point estimate and the first method to improve Static Prompt specifically on Free-form with a significant paired correctness shift. It does not yet prove a statistically stable Overall improvement because the clustered paired CI crosses zero. The near-zero entropy and exactly stable44.375% visual mass show that CA learned a fixed head/slot modality partition, not visibly sample-dependent attention routing. The residual values can still carry sample-conditioned image/text content, so the correct next test is checkpoint-level causal intervention (`delta=0`, shuffled Memory, fixed/mean residual) before adding seeds or claiming dynamic multimodal routing.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_mean_ca256_len20_seed44_20260827`; selected checkpoint `checkpoints/epoch_3`; test log `eval_test_epoch_3.log`; diagnostics `dynamic_prompt_diagnostics.jsonl`.

### 2026-08-28 - pathvqa_dynamic_prompt_mean_ca256_len20_seed44_20260827__intervention_zero

- Commit/config: commit `26ef735`; inference-only causal intervention on the selected epoch3 Dynamic Prompt checkpoint. The jointly trained20-token Soft Prompt remains unchanged, but the complete sample-conditioned CA residual is forced to exact zero for every test sample.
- Dataset and split: PathVQA test6,719 with858 image clusters; source training seed/data seed44/42.
- Controlled change: Dynamic Prompt residual only; backbone, checkpoint, prefix length, test order, templates, generation, and official evaluator exactly match the normal56.5412 run.
- Overall: **49.2930**; image-clustered95% CI **[48.1936,50.3944]**.
- Yes/No / Free-form: **87.1802 / 11.3494**.
- Yes/No class audit: `yes`90.5837% and `no`83.1824%.
- Per question type: how7.1942, other11.1111, what7.8803, when0.0000, where35.4988, why0.0000, yes/no87.1802; Free-form macro10.2807.
- Intervention audit:6,719/6,719 samples changed; zero warmup samples.
- Paired normal-minus-zero effect: **+7.2481 Overall**, +2.6472 Yes/No, and **+11.8558 Free-form**. Normal-only/zero-only correct counts are604/117 Overall (`McNemar p=6.36e-80`),157/68 Yes/No (`p=2.79e-9`), and447/49 Free-form (`p=1.86e-81`). The image-clustered paired95% CI for the Overall difference is **[+6.3431,+8.1816]**.
- Inference timing:742.5s for6,719 samples; TTFT mean0.048596s, weighted TPOT0.019972s/token, request mean0.101003s.
- Conclusion: the Dynamic residual is indispensable inside the jointly optimized checkpoint, especially for Free-form. This is not an independently trained Static Prompt baseline: the Soft Prompt co-adapted with CA, so the result proves branch necessity and co-adaptation rather than claiming that any Dynamic model must beat a separately optimized Static Prompt by7.25 points.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_mean_ca256_len20_seed44_20260827/eval_interventions/zero`; log `eval_intervention_zero.log`.

### 2026-08-28 - pathvqa_dynamic_prompt_mean_ca256_len20_seed44_20260827__intervention_mean_residual_lag32

- Commit/config: commit `26ef735`; inference-only intervention using normal sample residuals for the first32 calibration samples, then replacing every subsequent sample residual with their fixed average.
- Dataset and split: PathVQA test6,719 with858 image clusters; source training seed/data seed44/42.
- Controlled change: residual sample dependence only; all weights and evaluation settings match the normal run. The first32 samples are explicitly retained as calibration and excluded in the supplementary clean-effect calculation.
- Overall: **43.1910**; image-clustered95% CI **[42.1834,44.2155]**.
- Yes/No / Free-form: **79.8037 / 6.5237**.
- Yes/No class audit: `yes`78.5793% and `no`81.2419%.
- Per question type: how7.9137, other33.3333, what2.9186, when0.0000, where28.0742, why4.5455, yes/no79.8037; Free-form macro12.7976.
- Intervention audit:6,719 samples seen,6,687 changed,32 calibration samples.
- Paired normal-minus-mean effect: **+13.3502 Overall**, +10.0238 Yes/No, and **+16.6816 Free-form**. Normal-only/mean-only correct counts are1,014/117 Overall (`McNemar p=7.01e-179`),423/86 Yes/No (`p=1.81e-54`), and591/31 Free-form (`p=2.79e-135`). The image-clustered paired95% CI for Overall is **[+12.2733,+14.3957]**; after excluding the first32 samples, the effect remains+13.4141 with CI[+12.3604,+14.4930].
- Inference timing:802.9s; TTFT mean0.048430s, weighted TPOT0.019850s/token, request mean0.110921s.
- Conclusion: a constant domain-level residual is not merely insufficient; it is substantially worse than removing the residual entirely. Dynamic residual vectors are not interchangeable static offsets, and averaging them destroys information needed by both binary and Free-form predictions.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_mean_ca256_len20_seed44_20260827/eval_interventions/mean-residual`; log `eval_intervention_mean-residual.log`.

### 2026-08-28 - pathvqa_dynamic_prompt_mean_ca256_len20_seed44_20260827__intervention_lagged_memory32

- Commit/config: commit `26ef735`; inference-only intervention preserving the trained CA but replacing each sample's visual and question Memory with Memory from32 samples earlier. Dataset-order audit confirms zero same-image donor pairs after the first32 samples.
- Dataset and split: PathVQA test6,719 with858 image clusters; source training seed/data seed44/42.
- Controlled change: current-sample Memory alignment only; the first32 samples remain normal while6,687 use mismatched Memory. Main VLM image/question inputs remain untouched, so the intervention changes only the Dynamic Prompt branch.
- Overall: **48.5787**; image-clustered95% CI **[47.4625,49.6968]**.
- Yes/No / Free-form: **84.1761 / 12.9282**.
- Yes/No class audit: `yes`84.0859% and `no`84.2820%.
- Per question type: how7.1942, other16.6667, what8.6830, when0.0000, where42.4594, why0.0000, yes/no84.1761; Free-form macro12.5005.
- Intervention audit:6,719 samples seen,6,687 changed,32 warmup samples; no same-image pair among changed samples.
- Paired normal-minus-lagged effect: **+7.9625 Overall**, +5.6514 Yes/No, and **+10.2770 Free-form**. Normal-only/lagged-only correct counts are705/170 Overall (`McNemar p=4.56e-78`),284/94 Yes/No (`p=2.73e-23`), and421/76 Free-form (`p=6.25e-59`). The image-clustered paired95% CI for Overall is **[+6.9923,+8.8855]**. Excluding the first32 samples gives+8.0006 Overall with CI[+7.0470,+8.9920].
- Relative to zero residual: lagged Memory is-0.7144 Overall with clustered CI[-1.5219,+0.0754], trading-3.0042 Yes/No (`p=1.63e-7`) for+1.5788 Free-form (`p=0.00375`). Mismatched domain Memory therefore retains limited generic open-answer signal but loses the much larger benefit of correct sample alignment.
- Inference timing:748.4s; TTFT mean0.049211s, weighted TPOT0.019497s/token, request mean0.102236s.
- Conclusion: current-sample visual/question Memory is causally necessary. Although attention weights harden into an almost fixed modality allocation, the selected Value content remains strongly sample-dependent; Dynamic Prompt conditioning operates through values and residual direction, not through visibly dynamic attention weights.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_mean_ca256_len20_seed44_20260827/eval_interventions/lagged-memory`; log `eval_intervention_lagged-memory.log`.

### 2026-08-28 - pathvqa_dynamic_prompt_sparse_visual_layers5_11_17_slots8_ca128_init0050_relation0050_seed44_20260828

- Commit/config: commit `5cb805f`; the Dynamic Prompt20+CA256 method is retained unchanged and jointly trained with a 1,201,155-parameter Sparse Visual MMRL branch. Eight shared 1,024-dimensional Rep tokens use CA128/4 heads over image-level Mean-Pooled visual states and question-only text states, then enter native visual layers5/11/17 (0-based) through independent insert/strip paths. The actual `tanh(gamma_l)` residual scale starts at0.05 and local Relation0.05 is averaged over the three anchors.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed:44 /42.
- Controlled change: add the Sparse Visual branch to the exact seed44 Dynamic Prompt protocol. Relative to the aborted zero-scale attempt, only the initial visual residual scale changes from0 to0.05; Prompt LR0.3, Dynamic CA LR3e-4, Sparse Visual LR3e-4, architecture, Relation and all data/evaluation settings remain fixed.
- Validation Overall / Yes-No / Free-form by epoch: epoch1 **54.8171 / 88.5760 / 21.1551**; epoch2 **51.5897 / 87.4240 / 15.8583**; epoch3 **54.9129 / 88.2560 / 21.6656**. Epoch3 selected by Overall.
- Test Overall: **56.0202**; image-clustered95% bootstrap CI **[54.7117,57.3767]**.
- Yes/No / Free-form: **88.8757 / 23.1159**.
- Per question type: how13.6691, other55.5556, what17.0741, when16.6667, where64.2691, why4.5455, yes/no88.8757; Free-form question-type macro28.6300.
- Trainable parameters: Soft Prompt51,200 + Dynamic Prompt CA2,634,240 + Sparse Visual1,201,155 = **3,886,595**.
- Training:3 epochs,1,845 optimizer steps, runtime7,122.0s, reported train loss11.2830.
- Late diagnostics at step1,840: Sparse Visual grad norm0.1529 versus Dynamic Prompt0.9881; scales are0.04492/0.07520/0.05029 at layers5/11/17. Applied residual ratios are0.000660/0.034100/0.000321, so the branch is active but overwhelmingly dominated by layer11. Attention entropy is nearly zero at all anchors and visual masses settle near0.25/0.28125/0.50. Mean Sparse residual ratio is0.011694. Scaled Relation is only1.13e-7 and therefore does not materially control optimization.
- Versus Dynamic Prompt20+CA256: **-0.5210 Overall, -0.9518 Yes/No, -0.0893 Free-form**, while Free-form question-type macro changes by+6.2285. The macro gain is concentrated in small how/other/when categories and does not establish a primary-metric improvement.
- Evaluation timing: TTFT mean0.05545s; weighted TPOT0.019804s/token;50.496 decode tokens/s; request mean0.10601s.
- Conclusion: the0.05 initialization successfully fixes branch death, but the active Sparse Visual addition does not improve the main method. It perturbs binary calibration, leaves aggregate Free-form essentially unchanged and lowers both validation and test Overall. Do not run seed45 or tune this sparse architecture further under the current one-week budget; retain it as evidence that stronger internal visual adaptation is not complementary to the Dynamic Prompt interface under shared CE.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_sparse_visual_layers5_11_17_slots8_ca128_init0050_relation0050_seed44_20260828`; selected checkpoint `checkpoints/epoch_3`.

Correction (2026-08-28): the immediate recommendation to stop all tuning was too strong. Relative to the original Dynamic Prompt at the same epoch, Sparse Visual epoch1 changes Overall/Yes-No/Free-form by **+2.0131/+0.7360/+3.2866**, before collapsing in epoch2 and recovering in epoch3. This is a positive early signal followed by unstable co-adaptation, not evidence that the visual branch is intrinsically useless. One strict diagnostic is therefore permitted: reduce only Sparse Visual LR from3e-4 to3e-5. This can support an update-timescale/CE-competition explanation if it removes the epoch2 collapse, but cannot by itself prove or disprove gradient conflict.

### 2026-08-28 - pathvqa_dynamic_prompt_sparse_visual_layers5_11_17_slots8_ca128_init0050_relation0050_sparse_lr3e5_seed44_20260828

- Commit/config: commit `89deb94`; exact same Dynamic Prompt20+CA256 and Sparse Visual layers5/11/17 architecture as the3e-4 control, with Soft Prompt LR0.3, Dynamic CA LR3e-4, initial residual scale0.05 and Relation0.05 unchanged. The only controlled change is Sparse Visual LR **3e-4 -> 3e-5**.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed:44 /42.
- Validation Overall / Yes-No / Free-form by epoch: epoch1 **54.5295 / 88.2880 / 20.8679**; epoch2 **55.1366 / 88.1920 / 22.1761**; epoch3 **56.8461 / 88.8640 / 24.9202**. Epoch3 selected. Unlike the3e-4 control's54.8171 -> 51.5897 -> 54.9129 Overall trajectory, the lower-LR run improves monotonically and removes the epoch2 collapse.
- Test Overall: **57.5086**; image-clustered95% bootstrap CI **[56.1883,58.9046]**.
- Yes/No / Free-form: **89.6193 / 25.3500**.
- Yes/No class audit:1,816 `yes` questions at93.7225% and1,546 `no` questions at84.7995%. Relative to the original Dynamic Prompt, `yes` is unchanged and `no` changes by-0.4528 points; the aggregate binary difference is not significant.
- Per question type: how10.0719, other38.8889, what19.7738, when0.0000, where66.5893, why4.5455, yes/no89.6193; Free-form question-type macro23.3116.
- Trainable parameters: Soft Prompt51,200 + Dynamic Prompt CA2,634,240 + Sparse Visual1,201,155 = **3,886,595**.
- Training:3 epochs,1,845 optimizer steps, runtime7,122.0s, reported train loss11.3922.
- Final diagnostics at step1,840: Soft Prompt norm915.972; Dynamic/Sparse grad norms0.99976/0.01116. Sparse scales remain close to initialization at0.04980/0.05225/0.05151 for layers5/11/17. Applied residual ratios are only0.000464/0.000710/0.001016, with mean0.000730; unlike the3e-4 control, layer11 no longer dominates. Sparse attention entropy remains0.416/0.574/0.565 and visual mass0.306/0.318/0.844. Dynamic attention remains hard with entropy3.98e-5 and visual mass0.44375. Scaled Relation is only1.41e-8 and cannot explain the gain.
- Paired versus the original Dynamic Prompt20+CA256: **+0.9674 Overall, -0.2082 Yes/No, +2.1448 Free-form**. New-only/old-only correct counts are338/273 Overall (`McNemar p=0.00956`),128/135 Yes/No (`p=0.7115`), and210/138 Free-form (`p=0.000134`). Image-clustered paired95% CIs are **[+0.1985,+1.7252] Overall**, [-1.1138,+0.7405] Yes/No, and **[+0.8408,+3.4390] Free-form**. Predictions are textually identical on4,661/6,719 questions (69.37%).
- Paired versus the exact3e-4 Sparse Visual control: **+1.4883 Overall, +0.7436 Yes/No, +2.2341 Free-form**. New-only/old-only counts are397/297 Overall and237/162 Free-form; clustered paired95% CIs are **[+0.6213,+2.3085] Overall** and **[+0.8736,+3.6055] Free-form**.
- Conclusion: the pre-registered LR diagnostic succeeds. Sparse LR3e-4 over-adapts and destabilizes the jointly trained LLM-entry Prompt; reducing only its LR by10x removes the epoch2 collapse and produces statistically positive paired Overall and Free-form gains. This supports an update-timescale mismatch / unstable shared-CE co-adaptation explanation, not the stronger claim that LR alone proves gradient conflict. Because the final Sparse residual averages only0.073%, the result does not yet distinguish a causally useful inference-time visual correction from a training-time regularization/trajectory effect. A same-checkpoint Sparse-off intervention is required before claiming direct visual complementarity.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_sparse_visual_layers5_11_17_slots8_ca128_init0050_relation0050_sparse_lr3e5_seed44_20260828`; selected checkpoint `checkpoints/epoch_3`; test log `eval_test_epoch_3.log`; diagnostics `dynamic_prompt_diagnostics.jsonl`.

Storage correction (2026-08-28): by explicit user direction, the `checkpoints/` and `final/` weight directories for both completed dual-path Sparse Visual runs (LR3e-4 and LR3e-5) were deleted after their results were fully recorded. Evaluation logs, summaries, predictions, comparisons and diagnostics remain at the recorded output roots. The57.5086 result remains valid historical evidence, but its checkpoint can no longer support the planned Sparse-off intervention or direct reuse.

### 2026-08-29 - pathvqa_dynamic_prompt_sparse_visual_single_pass_layers5_11_17_slots8_ca128_lr3e5_seed44_20260828

- Commit/config: commit `e3715c0`; corrected single-pass Sparse Visual baseline using `Strip(Block([Rep; h]))` at visual layers5/11/17. It retains the independently trainable20-token Prompt, Dynamic CA256/8 heads over Mean-Pooled visual/question Memory, shared8x1024 visual Rep base, shared Visual CA128/4 heads and Sparse LR3e-5. Residual Scale, Relation and a direct shared-S text bridge are absent.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed:44 /42.
- Controlled change: establish the corrected single-pass reference after removing the historical dual execution path; all three experiments in this suite use the same data order,3 epochs, Prompt LR0.3, Dynamic CA LR3e-4 and Sparse LR3e-5.
- Validation Overall / Yes-No / Free-form by epoch: epoch1 **55.0567 / 87.9360 / 22.2719**; epoch2 **56.2071 / 88.0640 / 24.4416**; epoch3 **57.5172 / 89.7280 / 25.3989**. Epoch3 selected.
- Test Overall: **57.7913**; image-clustered95% bootstrap CI **[56.4283,59.1711]**.
- Yes/No / Free-form: **89.7680 / 25.7671**.
- Per question type: how9.3525, other38.8889, what20.0292, when0.0000, where68.4455, why4.5455, yes/no89.7680; Free-form question-type macro23.5436.
- Trainable parameters: Prompt51,200 + Dynamic CA2,634,240 + Sparse Visual1,201,152 = **3,886,592**.
- Training:3 epochs,1,845 optimizer steps, runtime6,914.1s, reported train loss11.3922.
- Diagnostics:93 rows through step1,840. Over the last30 rows, Prompt norm875.14 and grad norm0.01340; Dynamic/Sparse grad norms0.7821/0.5845. Dynamic attention again hardens to normalized entropy5.23e-5 with44.375% visual mass. Dynamic delta/base averages0.4781. Sparse Rep/input and output/input norm ratios average0.7834 and1.1062, confirming a strongly active single-pass branch rather than the historical0.073% residual-scale regime.
- Suite comparison: this is the winner. It exceeds the shared-S-Memory keep-P variant by **+1.6520 Overall**, +0.7436 Yes/No and **+2.5618 Free-form**. Baseline-only/bridge-only correct counts are381/270 Overall and232/146 Free-form; McNemar p-values are1.55e-5 and1.14e-5. The image-clustered paired95% CI for Overall is **[+0.9157,+2.4331]**.
- Historical comparison: its point estimate is+0.2827 Overall and+0.4171 Free-form above the deleted-checkpoint dual-path57.5086 run, but that is an architecture change rather than a same-checkpoint intervention and is not used as causal evidence.
- Evaluation timing: TTFT mean0.079574s, weighted TPOT0.021946s/token,45.566 decode tokens/s, request mean0.137107s.
- Conclusion: the corrected single-pass Sparse Visual method not only preserves the low-LR gain but establishes the new PathVQA seed44 best point estimate. The expensive historical dual block execution, explicit residual scale and Relation are not required for this result. This checkpoint is the supported reference for any additional seed or causal Sparse-off analysis.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_sparse_visual_single_pass_layers5_11_17_slots8_ca128_lr3e5_seed44_20260828`; selected checkpoint `checkpoints/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`.

### 2026-08-29 - pathvqa_dynamic_prompt_shared_s_memory_main_merger_keep_p_layers5_11_17_slots8_ca128_lr3e5_seed44_20260828

- Commit/config: commit `e3715c0`; exact single-pass baseline plus a direct shared-S text bridge. The8 last-anchor Rep outputs are mapped by the frozen input-aligned main `visual.merger`, reduced to one sample-level S-Memory token and appended as the third Text CA Memory. The independently trainable20-token Prompt remains Query and residual base.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed:44 /42.
- Controlled change versus the winning baseline: enable only the parameter-free S-Memory bridge; all trainable tensors, learning rates, initialization, data order and evaluation settings remain identical.
- Validation Overall / Yes-No / Free-form by epoch: epoch1 **52.1649 / 86.7200 / 17.7090**; epoch2 **54.3378 / 88.0320 / 20.7403**; epoch3 **56.3189 / 89.3440 / 23.3886**. Epoch3 selected.
- Test Overall: **56.1393**; image-clustered95% bootstrap CI **[54.8226,57.5498]**.
- Yes/No / Free-form: **89.0244 / 23.2052**.
- Per question type: how11.5108, other27.7778, what17.3294, when0.0000, where65.4292, why4.5455, yes/no89.0244; Free-form question-type macro21.0988.
- Trainable parameters: unchanged at **3,886,592**; the reused main Visual Merger remains frozen and is held by weak reference rather than registered again.
- Training:3 epochs,1,845 optimizer steps, runtime6,939.8s, reported train loss11.3500.
- Diagnostics:93 rows through step1,840. The bridge is not dead: last30 mean shared-S parameter grad is0.02356, S-Memory interface grad is0.00905 and total Sparse grad is0.6260. Text CA assigns a stable23.752% attention mass to S-Memory,43.166% to ordinary visual Memory and33.083% to text; normalized entropy is1.91e-4. S-Memory norm averages54.38, while Dynamic delta/base remains a normal0.4417.
- Paired effect versus single-pass baseline: **-1.6520 Overall**, -0.7436 Yes/No and **-2.5618 Free-form**. Bridge-only/baseline-only correct counts are270/381 Overall and146/232 Free-form. The image-clustered paired95% CI for bridge-minus-baseline Overall is **[-2.4331,-0.9157]**; predictions are identical on4,589/6,719 questions.
- Evaluation timing: TTFT mean0.079963s, weighted TPOT0.020459s/token,48.878 decode tokens/s, request mean0.136093s.
- Conclusion: reject the direct shared-S bridge. It receives healthy CE gradients and substantial stable attention yet degrades every primary aggregate metric throughout training. The failure is therefore not branch death; the extra shortcut supplies a competing representation that displaces the already effective native visual/question Memories and worsens joint optimization.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_shared_s_memory_main_merger_keep_p_layers5_11_17_slots8_ca128_lr3e5_seed44_20260828`; selected checkpoint `checkpoints/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`.

### 2026-08-29 - pathvqa_dynamic_prompt_shared_s_memory_main_merger_no_trainable_p_layers5_11_17_slots8_ca128_lr3e5_seed44_20260828

- Commit/config: commit `e3715c0`; identical to the keep-P shared-S bridge except the same seed44-initialized20-token P0 is frozen. P0 retains Query positions and prefix length, while Dynamic CA and Sparse Visual remain trainable.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed:44 /42.
- Controlled change versus the keep-P bridge: remove only the51,200 trainable Prompt parameters; no sequence length, Query initialization, Memory, backbone or scheduling change.
- Validation Overall / Yes-No / Free-form by epoch: epoch1 **51.4140 / 86.3360 / 16.5922**; epoch2 **53.7945 / 87.0400 / 20.6445**; epoch3 **53.8105 / 87.0080 / 20.7084**. Epoch3 narrowly selected; learning essentially plateaus after epoch2.
- Test Overall: **54.7105**; image-clustered95% bootstrap CI **[53.3957,56.0586]**.
- Yes/No / Free-form: **87.4479 / 21.9243**.
- Per question type: how12.2302, other16.6667, what17.3294, when0.0000, where55.9165, why0.0000, yes/no87.4479; Free-form question-type macro17.0238.
- Trainable parameters: Dynamic CA2,634,240 + Sparse Visual1,201,152 = **3,835,392**; Prompt trainable parameters are exactly0.
- Training:3 epochs,1,845 optimizer steps, runtime6,929.2s, reported train loss12.3435.
- Diagnostics: P0 norm remains4.91334 with exactly zero gradient. The bridge remains active: last30 shared-S parameter/interface grad norms are0.01944/0.01780 and S-Memory receives35.000% attention. However Dynamic delta/base explodes to a last30 mean **76.77x** because the frozen token-embedding P0 is tiny relative to the learned residual. Dynamic CA is forced to reconstruct nearly the entire domain Prompt instead of refining a learned base.
- Paired effect versus keep-P bridge: **-1.4288 Overall**, -1.5764 Yes/No and-1.2809 Free-form. No-P-only/keep-P-only counts are297/393 Overall,141/194 Yes/No and156/199 Free-form; McNemar p-values are0.000292,0.00443 and0.0257. The image-clustered paired95% CI for no-P-minus-keep-P Overall is **[-2.2509,-0.6522]**.
- Paired effect versus winning baseline: **-3.0808 Overall**, -2.3200 Yes/No and-3.8427 Free-form; clustered paired95% CI **[-4.0072,-2.2300]**.
- Evaluation timing: TTFT mean0.081610s, weighted TPOT0.019485s/token,51.321 decode tokens/s, request mean0.137366s.
- Conclusion: reject replacing the independent trainable Prompt with frozen P0 plus shared S. The learned P is not redundant scaffolding; it supplies the high-capacity domain anchor around which sample-conditioned CA can operate as a residual. Freezing it harms both binary calibration and open answers and produces a pathological residual/base scale ratio.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_shared_s_memory_main_merger_no_trainable_p_layers5_11_17_slots8_ca128_lr3e5_seed44_20260828`; selected checkpoint `checkpoints/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`.

### 2026-08-29 - pathvqa_dynamic_prompt_raw_shared_s_separate_residual_keep_p_layers5_11_17_slots8_ca128_lr3e5_seed44_20260829

- Commit/config: commit `26f95ed`; corrected raw Shared-S keep-P experiment. It preserves the57.79 single-pass baseline's independently trainable P20, original CA256 over Mean-Pooled visual/question Memory, and Sparse Visual injections at layers5/11/17. The unconditioned8x1024 shared parameter bank S is separately mapped by the frozen main `visual.merger` into2 LLM-space tokens; a new zero-output-initialized CA128/4-head branch reads those tokens into20 extra Prompt residuals. No conditioned visual Rep is exported.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed:44 /42.
- Controlled change versus the57.79 baseline: add only the raw-S-to-text CA128 residual branch. P20, original visual/question Dynamic CA, Sparse Visual architecture, initialization, data order,3 epochs, Prompt LR0.3, Dynamic/Shared-S CA LR3e-4, Sparse LR3e-5 and evaluator remain matched.
- Validation Overall / Yes-No / Free-form by epoch: epoch1 **54.53 / 88.16 / 21.00**; epoch2 **53.49 / 88.58 / 18.51**; epoch3 **54.75 / 88.61 / 21.00**. Epoch3 selected.
- Test Overall: **54.9487**; image-clustered95% bootstrap CI **[53.65,56.26]**.
- Yes/No / Free-form: **88.3105 / 21.5371**; Free-form question-type macro20.6440.
- Per question type: how12.2302, other27.7778, what15.5053, when0.0000, where63.8051, why4.5455, yes/no88.3105.
- Trainable parameters: P51,200 + original Dynamic CA2,634,240 + raw-S CA1,323,520 + Sparse Visual1,201,152 = **5,210,112**.
- Training:3 epochs, runtime6,960s, reported train loss11.44.
- Late diagnostics over the last30 rows: P norm829.44; original Dynamic delta/base0.4598; raw-S residual/base0.03949; raw-S CA grad0.12697; shared-S parameter grad0.03170; mapped-S interface grad0.001309; Sparse total grad0.40464. The branch is active but small. More importantly, visual attention mass at layers5/11/17 becomes47.86%/96.50%/91.16%, versus the baseline's approximately67%/50%/62% final pattern, showing that CE coupling through raw S drives the late visual anchors toward near visual-only routing.
- Paired effect versus the exact57.7913 baseline: **-2.8427 Overall**, -1.4575 Yes/No and **-4.2300 Free-form**. Variant-only/baseline-only correct counts are235/426 Overall,97/146 Yes/No and138/280 Free-form; McNemar p-values are9.94e-14,0.00201 and3.32e-12. The image-clustered paired95% CI for Overall is **[-3.6682,-2.0402]**.
- Evaluation timing: TTFT mean0.053676s, weighted TPOT0.019891s/token,50.273 decode tokens/s, request mean0.106494s.
- Conclusion: reject the separate raw-S residual architecture. This is not branch death, excessive residual magnitude or a mere test fluctuation. The controlled branch addition significantly harms both answer categories and coincides with a major reorganization of visual CA at layers11/17. This is strong evidence for cross-branch optimization interference, but the current run changes both the forward residual and the backward path; a text-side stop-gradient control would be required to distinguish harmful shared gradients from harmful raw-S residual content.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_raw_shared_s_separate_residual_keep_p_layers5_11_17_slots8_ca128_lr3e5_seed44_20260829`; selected checkpoint `checkpoints/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`.

### 2026-08-29 - pathvqa_dynamic_prompt_raw_shared_s_direct_prompt_layers5_11_17_slots8_ca128_lr3e5_seed44_20260829

- Commit/config: commit `26f95ed`; corrected pure raw Shared-S experiment. Independent P and frozen P0 are both absent. The unconditioned8x1024 S bank is mapped by the frozen main `visual.merger` into its native2x2560 outputs, which directly form the LLM prefix base and the original CA256 queries over Mean-Pooled visual/question Memory. The same raw S remains the visual Rep basis for layers5/11/17; no conditioned Rep is exported and no token expander is added.
- Dataset and split: PathVQA train19,654; validation6,259 for epoch selection; test6,719 with858 image clusters.
- Seed / data seed:44 /42.
- Controlled change versus the57.79 baseline: replace independent P20 with the2 native `visual.merger(raw S)` tokens; all visual architecture, Dynamic CA256, Sparse LR3e-5, Dynamic LR3e-4, data order, training length and evaluator remain matched.
- Validation Overall / Yes-No / Free-form by epoch: epoch1 **49.93 / 83.78 / 16.18**; epoch2 **52.12 / 88.06 / 16.27**; epoch3 **51.80 / 87.84 / 15.86**. Epoch2 selected.
- Test Overall: **51.6446**; image-clustered95% bootstrap CI **[50.32,53.02]**.
- Yes/No / Free-form: **87.3290 / 15.9071**; Free-form question-type macro12.5477.
- Per question type: how5.7554, other11.1111, what11.7840, when0.0000, where46.6357, why0.0000, yes/no87.3290.
- Trainable parameters: original Dynamic CA2,634,240 + Sparse Visual1,201,152 = **3,835,392**; independent Prompt parameters are exactly0 and effective prefix length is2.
- Training:3 epochs, runtime6,812s, reported train loss13.16.
- Late diagnostics over the last30 rows: mapped raw-S Prompt norm70.33; Dynamic delta/base **2.8340**; shared-S parameter grad0.67544; mapped-S interface grad0.05325; Sparse total grad0.69522. Dynamic attention hardens to81.25% visual mass at the final step. The high gradients prove raw S receives CE, but its3e-5 optimizer group and2-token capacity leave a nearly static, low-capacity base while CA256 must generate a residual almost3x larger than that base.
- Paired effect versus the exact57.7913 baseline: **-6.1467 Overall**, -2.4390 Yes/No and **-9.8600 Free-form**. Variant-only/baseline-only correct counts are268/681 Overall,158/240 Yes/No and110/441 Free-form; McNemar p-values are4.08e-42,4.63e-5 and6.45e-48. The image-clustered paired95% CI for Overall is **[-7.0982,-5.2028]**.
- Evaluation timing: TTFT mean0.053031s, weighted TPOT0.019733s/token,50.675 decode tokens/s, request mean0.102321s.
- Conclusion: reject direct replacement of P20 by native2-token raw S. This run diagnoses a different failure from the keep-P version: the frozen Merger output is trainable through S, but a shared parameter constrained to Sparse LR3e-5 cannot simultaneously behave like the successful LR0.3 textual domain anchor, and two prefix positions are insufficient for PathVQA Free-form adaptation. Raising S to Prompt LR would destroy the controlled visual optimization regime rather than cleanly solve the conflict.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_raw_shared_s_direct_prompt_layers5_11_17_slots8_ca128_lr3e5_seed44_20260829`; selected checkpoint `checkpoints/epoch_2`; diagnostics `dynamic_prompt_diagnostics.jsonl`.

### 2026-08-29 - pathvqa_dynamic_prompt_asymmetric_shared_s_text_owned_visual_readonly_layers5_11_17_slots8_adapter128_seed44_20260829

- Commit/config: commit `8da2390`; the20x2560 trainable LLM Prompt is the sole shared S and remains in the Prompt LR0.3 group. The visual branch can only read `detach(LayerNorm(S))`, maps20 Prompt tokens to8 slots with a learned Token Mixer and2560->128->1024 adapter, and then uses the existing CA128/4-head single-pass injections at visual layers5/11/17. Dynamic Text CA256 remains at3e-4, while the visual adapter, Visual CA and layer embeddings use3e-5. There is no independent visual S, second P, Relation or `visual.merger`.
- Dataset and split: PathVQA train19,654; fixed full validation6,259 with832 image clusters. Per the current development protocol, only epoch3 Validation was evaluated; Test was not run.
- Seed / data seed:44 /42.
- Controlled change versus the single-pass baseline: replace the independent8x1024 visual Rep bank with a detached low-rank projection of the existing P20/S, while preserving Prompt length/init/LR, Dynamic CA, visual anchor layers, Visual CA, data order and3-epoch schedule.
- Fixed epoch3 Validation Overall: **56.8142**; image-clustered standalone95% CI **[55.3244,58.2287]**.
- Yes/No / Free-form: **88.2240 /25.4946**; Free-form question-type macro19.6369.
- Binary class audit: among1,712 `yes` references, baseline/new accuracies are95.3271/95.6776 (+0.3505); among1,413 `no` references they are82.9441/79.1932 (**-3.7509**). The aggregate binary loss is therefore an amplified affirmative bias, not a uniform recognition decline.
- Per question type: how9.3023, other14.2857, what19.5447, when0.0000, where69.9267, why4.7619, yes/no88.2240.
- Trainable parameters: S/P51,200 + Dynamic CA2,634,240 + Sparse Visual1,651,872 = **4,337,312**.
- Training:3 epochs,1,845 optimizer steps, runtime6,893.1s, reported train loss11.4963.
- Late diagnostics over the last30 rows: S/P grad0.01487; Dynamic/Sparse/visual-adapter grad norms0.7926/0.5937/0.2124; the visual-to-S gradient-block audit is1.0 for every diagnostic row. Token-Mixer normalized entropy0.4435 and adapter Rep norm3.399 confirm a live, non-collapsed adapter. Dynamic delta/base0.4689, visual mass46.876% and entropy0.000197 remain close to the baseline text-side branch.
- Training trajectory: visual text-dominance exists from the first0-280-step window, where layers5/11/17 visual mass is35.58%/29.13%/29.35% versus baseline59.48%/54.76%/62.49%; it is therefore an architectural/query-source bias rather than a late-training accident. Adapter Rep norm rises0.623 ->3.366 and its gradient0.0427 ->0.1974, while Token-Mixer entropy remains effectively fixed0.4443 ->0.4435. The feature projections amplify the branch, but the arbitrary20-to-8 token routing does not discover meaningful specialization.
- Visual-side mechanism shift: layers5/11/17 Visual CA mass becomes28.75%/27.31%/28.65%, versus baseline68.43%/50.26%/61.09%. Rep/input ratios increase to1.588/1.486/0.678 versus baseline1.173/0.831/0.346. The detached text-owned anchor therefore makes the visual branch stronger but markedly text-memory dominated.
- Paired effect versus the exact single-pass baseline epoch3 Validation57.5172: **-0.7030 Overall**, -1.5040 Yes/No and +0.0957 Free-form. New-only/baseline-only correct counts are229/273 Overall,82/129 Yes/No and147/144 Free-form; McNemar p-values are0.0549,0.00148 and0.9067. The image-clustered paired95% CI for Overall is **[-1.4045,+0.0161]**.
- Evaluation timing: TTFT mean0.053565s, weighted TPOT0.019811s/token,50.478 decode tokens/s, request mean0.105524s.
- Conclusion: gradient decoupling works as designed and rescues raw hard sharing from a6.15-point failure to a near-baseline result, but it does not improve the supported method. Free-form is statistically tied while binary calibration degrades significantly. The remaining failure is forward over-coupling, not backward gradient pollution: replacing the independent visual Rep basis with text-derived S causes Visual CA to abandon visual Memory and amplifies Rep strength. Do not add seed45 for this pure replacement architecture. Any final rescue must preserve the independent visual basis and add only a bounded detached-S residual; that would be a new hypothesis rather than a retune of this run.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_asymmetric_shared_s_text_owned_visual_readonly_layers5_11_17_slots8_adapter128_seed44_20260829`; checkpoint `checkpoints/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`; evaluation `eval_validation/epoch_3`.

### 2026-08-30 - pathvqa_dynamic_prompt_full_workspace_z32_d1024_blocks3_private_p20_private_s8_seed44_20260829

- Commit/config: commit `deebda4`; preserve the exact supported private baseline components (P20 at LR0.3, Text CA256/8 heads at3e-4, independent visual S8, shared private Visual CA128/4 heads at3e-5 and single-pass insert/strip at visual layers5/11/17). Add a32x1024 sample-conditioned workspace Z that is sequentially updated at the three anchors by independent full-token Cross-Attention, Self-Attention and FFN4096 blocks. Full current-layer visual tokens and full question-token embeddings are the workspace Memory. Separate Text CA1024/16-head and three Visual CA1024/16-head residual readers consume Z; their output projections start at exact zero, and Z is never concatenated into the original private CA Memories.
- Dataset and split: PathVQA train19,654; fixed full validation6,259 with832 image clusters. Only epoch3 Validation was evaluated under the current protocol; Test was not run.
- Seed / data seed:44 /42.
- Controlled change versus the single-pass baseline: add only the full-capacity shared workspace trunk and its four separate residual readers. The private P, private visual S, original Text/Visual CAs, anchor layers, injection rule, data order and their learning rates remain present. Workspace LR is1e-4.
- Fixed epoch3 Validation Overall: **59.4504**; image-clustered standalone95% CI **[58.0231,60.8857]**.
- Yes/No / Free-form: **90.6240 /28.3663**; Free-form question-type macro19.4184.
- Per question type: how8.5271, other14.2857, what23.0377, when0.0000, where70.6601, why0.0000, yes/no90.6240.
- Trainable parameters: Prompt51,200 + Dynamic CA2,634,240 + private Sparse Visual1,201,152 + Shared Workspace73,009,664 = **76,896,256**.
- Training:3 epochs,1,845 optimizer steps, runtime7,322s, reported train loss10.93. This is408s /5.9% slower than the exact baseline's6,914.1s despite19.8x trainable parameters.
- Paired effect versus the exact single-pass baseline epoch3 Validation57.5172/89.7280/25.3989: **+1.9332 Overall, +0.8960 Yes/No and +2.9675 Free-form**. Workspace-only/baseline-only correct counts are352/231 Overall,126/98 Yes/No and226/133 Free-form; exact McNemar p-values are6.13e-7,0.0710 and1.05e-6. Image-clustered paired95% CIs are **[+1.1747,+2.7132] Overall**, [0.0000,+1.7948] Yes/No and **[+1.8602,+4.1721] Free-form**. Predictions are textually identical on4,478/6,259 questions (71.55%).
- Binary class audit: `yes` improves by+1.9276 points (45 new-only /12 baseline-only, p=1.31e-5, paired clustered CI[+1.0782,+2.8324]); `no` changes by-0.3539 (81/86, p=0.7570, CI[-2.1161,+1.5626]). The aggregate binary gain is affirmative-side, but the primary Overall improvement is not a binary-calibration artifact because the larger Free-form gain is independently significant.
- Mechanism trajectory: over the first30 versus last30 diagnostic rows, Workspace grad remains healthy0.6160->0.5745 while private Sparse Visual grad falls0.1244->0.0615. Workspace visual delta/private-Rep rises2.836x->5.246x and total Rep/input rises2.479x->5.472x, yet frozen visual Block output/input stays stable1.112x->1.107x. The shared visual path therefore becomes functionally dominant without causing a numerical backbone-output explosion.
- Workspace behavior: full-token attention becomes strongly selective (layer5/11/17 normalized entropy first30 0.888/0.906/0.821 -> last30 0.377/0.365/0.226), while final text and visual readers remain nearly uniform over32 Z slots (about0.9998 normalized entropy). Current evidence supports a useful deep full-token workspace with global/mean-like downstream readout; it does not yet establish semantic specialization among the32 slots.
- Final-step diagnostics: Dynamic and Workspace-text delta/base are0.3477 and0.2219; private Sparse grad0.0438 versus Workspace0.5790; layer5/11/17 Workspace visual delta/private-Rep are7.310/5.305/2.671; aggregate Rep/input4.977 and Block output/input1.085. The high score coexists with shared-path takeover, so retaining private branches is structurally true but cooperative contribution from both paths remains unproven.
- Evaluation timing: TTFT mean0.058198s, weighted TPOT0.019724s/token,50.698 decode tokens/s, request mean0.104538s. Timing is recorded but not used for a strict cross-run claim because the baseline was evaluated under a different runtime session.
- Conclusion: this is the new PathVQA seed44 development best and validates the high-capacity-first strategy. It clears the pre-registered success rule with a significant Overall gain driven primarily by Free-form improvements. Before parameter reduction, run seed45 for replication and perform same-checkpoint inference interventions that separately disable/scale the Workspace text and visual residual readers; these are required to distinguish useful shared coordination from a high-capacity visual takeover and to choose a principled slimming target.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_dynamic_prompt_full_workspace_z32_d1024_blocks3_private_p20_private_s8_seed44_20260829`; checkpoint `checkpoints/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`; evaluation `eval_validation/epoch_3`.

### 2026-08-30 - pathvqa_lora_full_model_attention_r8_seed44_20260830

- Dataset and split: PathVQA train19,654; fixed full validation6,259 with832 image clusters. Only epoch3 Validation was evaluated under the current protocol; Test was not run.
- Seed / data seed:44 /42.
- Controlled method: full-model Attention LoRA-r8 with alpha16, dropout0.05 and LR1e-4. It targets qkv/proj in all24 visual Attention layers and q/k/v/o in all36 LLM Self-Attention layers, for48 visual +144 language =192 selected Linear modules. Micro-batch1 with gradient accumulation32 gives effective batch32; training lasts3 epochs.
- Fixed epoch3 Validation Overall: **59.3386**; image-clustered standalone95% CI **[57.8839,60.7231]**.
- Yes/No / Free-form: **92.1920 /26.5795**; Free-form question-type macro23.5619.
- Per question type: how12.4031, other21.4286, what19.7802, when7.6923, where75.3056, why4.7619, yes/no92.1920.
- Trainable parameters: expected and audited actual **7,077,888**, or0.159236% of4,444,893,696 total parameters.
- Training:3 epochs,1,845 optimizer steps, runtime14,827.47s, reported train loss0.588059.
- Paired effect of Full Workspace minus LoRA on the identical Validation questions: **+0.1118 Overall**, **-1.5680 Yes/No** and **+1.7869 Free-form**. Workspace-only/LoRA-only correct counts are329/322 Overall,103/152 Yes/No and226/170 Free-form; exact McNemar p-values are0.8141,0.00258 and0.00564. Image-clustered paired95% CIs are **[-0.7669,+0.9717] Overall**, **[-2.5633,-0.5853] Yes/No** and **[+0.2844,+3.2611] Free-form**. Their predictions are textually identical on4,137/6,259 questions (66.10%).
- Capability decomposition: Full Workspace exceeds LoRA by+3.2575 on `what` but trails by-4.6455 on `where`. Within Yes/No, Workspace is+2.9206 on `yes` references and-7.0064 on `no` references, so LoRA's aggregate binary advantage mainly reflects markedly better negative-class calibration rather than a uniform gain over both labels.
- Evaluation timing: TTFT mean0.057489s, weighted TPOT0.030869s/token,32.395 decode tokens/s, request mean0.131781s. Timing is descriptive only because the two methods were evaluated in different runtime sessions.
- Conclusion: Full Workspace and full-model LoRA-r8 are statistically tied on Overall at seed44, but not functionally equivalent. LoRA is10.87x smaller and significantly stronger on Yes/No, while Full Workspace is significantly stronger on Free-form and `what`, which is the more relevant evidence for sample-conditioned multimodal coordination. This prevents an Overall-only superiority claim but establishes LoRA as a strong, genuinely matched performance baseline rather than evidence that the Workspace idea failed. Cross-dataset SLAKE validation now has higher priority than PathVQA seed45.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r8_seed44_20260830`; checkpoint `checkpoints/epoch_3`; training log `train.log`; evaluation `eval_validation/epoch_3` and `eval_validation_epoch_3.log`.

### 2026-08-30 - slake_dynamic_prompt_full_workspace_z32_d1024_blocks3_private_p20_private_s8_seed44_20260830

- Commit/config: commit `4a68586`; exact cross-dataset transfer of the PathVQA Full Workspace architecture. It keeps P20, private Text CA256/8 heads, independent visual S8, private Visual CA128/4 heads and single-pass visual injections at layers5/11/17. The added Workspace uses Z32x1024, three independent full-token Cross-Attention/Self-Attention/FFN4096 blocks, one Text reader CA1024/16 heads and three Visual reader CAs1024/16 heads. All architecture and optimizer hyperparameters were fixed before seeing SLAKE results.
- Dataset and split: SLAKE train.json for3 training epochs; official test.json with2,094 questions for the single fixed epoch3 evaluation. Test contains836 CLOSED /1,258 OPEN,267 KVQA /1,827 VQA,1,061 EN /1,033 ZH samples.
- Seed / data seed:44 /42.
- Controlled change: transfer the complete PathVQA Workspace method to SLAKE without per-dataset architecture or learning-rate tuning. Prompt/Dynamic/private-Sparse/Workspace learning rates remain0.3/3e-4/3e-5/1e-4; effective batch is32.
- Official Test Overall: **78.37** (1,641/2,094 correct).
- CLOSED / OPEN: **84.09 /74.56**.
- KVQA / VQA: **63.30 /80.57**.
- EN / ZH: **78.79 /77.93**.
- Trainable parameters: **76,896,256**. Exact decomposition is P20 51,200; private Text CA2,634,240; private Sparse Visual1,201,152; three Workspace update blocks50,396,160; three Workspace Visual readers12,598,272; Workspace Text reader7,349,760; text-to-Workspace projection/norm2,627,584; Workspace seeds/type/layer embeddings37,888.
- Training:3 epochs,924 optimizer steps, runtime5,195s, reported train loss3.335.
- Paired effect versus SLAKE Static Prompt Tuning seed44 74.40: **+3.9637 Overall** with145 Workspace-only and62 Static-only correct questions, exact McNemar `p=7.65e-9`. Effects are +3.4689 CLOSED (`p=0.00169`), +4.2925 OPEN (`p=1.64e-6`), +0.7491 KVQA (`p=0.856`), +4.4335 VQA (`p=9.30e-10`), +3.3930 EN (`p=0.000223`) and +4.5499 ZH (`p=1.38e-5`). The gain is robust but is concentrated in visual VQA rather than knowledge questions.
- Mechanism diagnostics over47 rows, steps0..920: Workspace grad remains active but declines0.6864 ->0.3625, while private Sparse grad rises0.1711 ->0.2005. Dynamic Prompt attention hardens and remains text-heavy in aggregate (last15 visual/text mass30.63%/69.38%). In contrast, Workspace full-token updates become almost visual-only: last15 visual mass at layers5/11/17 is95.22%/99.48%/99.85%. The Workspace Text-reader residual/base falls22.49% ->9.00%, and all Text/Visual readers remain nearly uniform over Z32 (normalized entropy about0.9997-0.9999). Workspace visual residual/private-Rep ends at0.558x/2.080x/1.038x by layer.
- Evaluation timing: TTFT mean0.073514s, weighted TPOT0.019453s/token,51.407 decode tokens/s, request mean0.121174s.
- Conclusion: cross-dataset performance generalization is established: the fixed Workspace significantly improves both PathVQA and SLAKE, especially OPEN/VQA questions. The current76.90M implementation is nevertheless not an acceptable final efficiency point, and the intended multimodal-workspace interpretation remains unsupported on SLAKE because full-token Workspace updates nearly ignore text and downstream slot readers are uniform. Preserve this checkpoint as the high-capacity teacher/reference. Before any width or slot sweep, use same-checkpoint reader interventions to identify indispensable branches; then prioritize recurrent sharing of the three update blocks and sharing of the three Visual readers. Modality-balanced visual/text attention is a separate performance/mechanism correction and must not be conflated with the first parameter-reduction control.
- Strategy correction (2026-08-30): parameter reduction is intentionally postponed. With approximately475 visual versus15 question tokens per batch sample, a joint softmax assigns about96.9% aggregate mass to vision even under equal logits, closely matching the observed95-99.8% visual mass. The next controlled experiment therefore keeps full capacity and replaces joint visual/text competition with separate modality softmax branches plus learned fusion. Weight sharing, reader removal and FFN reduction resume only after the highest-performing architecture is fixed.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_dynamic_prompt_full_workspace_z32_d1024_blocks3_private_p20_private_s8_seed44_20260830`; checkpoint `checkpoints/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`; evaluation `eval_test/epoch_3` and `eval_test_epoch_3.log`.

### 2026-08-30 - slake_dynamic_prompt_full_workspace_17only_z32_d1024_blocks1_private_p20_private_s8_seed44_20260830

- Commit/config: commit `d2641a3`; retrained layer ablation of the exact SLAKE Full Workspace method. Private visual injection, Workspace update and Workspace visual readout are all retained only at visual layer17; layers5/11 and their independent Workspace blocks/readers are absent. P20, private Text CA256/8 heads, independent visual S8, private Visual CA128/4 heads, Z32x1024, FFN4096, Workspace Text reader and all learning rates remain unchanged.
- Dataset and split: SLAKE train.json for3 epochs; official test.json with2,094 questions evaluated once at epoch3.
- Seed / data seed:44 /42.
- Controlled change: visual anchor layers `[5,11,17] -> [17]`, which also changes Workspace blocks/readers `3 -> 1`; no other architecture, optimizer, data-order or evaluation change.
- Official Test Overall: **78.37** (1,641/2,094 correct), exactly equal to the three-layer reference.
- CLOSED / OPEN: **84.57 /74.24**.
- KVQA / VQA: **62.92 /80.62**.
- EN / ZH: **79.17 /77.54**.
- Trainable parameters: **34,895,872**, down42,000,384 / **54.62%** from76,896,256.
- Training:3 epochs,924 optimizer steps, runtime4,705.84s, reported train loss3.2140. Runtime is489.16s /9.42% lower than the three-layer run's5,195s.
- Paired effect versus the exact three-layer Workspace: Overall difference **0.0000**, with70 layer17-only-only and70 three-layer-only correct questions, exact McNemar `p=1.0`. Normalized predictions are identical on1,834/2,094 questions. Subgroup differences are all nonsignificant: CLOSED+0.4785 (`p=0.683`), OPEN-0.3180 (`p=0.747`), KVQA-0.3745 (`p=1.0`), VQA+0.0547 (`p=1.0`), EN+0.3770 (`p=0.712`) and ZH-0.3872 (`p=0.728`).
- Diagnostics:47 rows through step920. First15 -> last15 Workspace grad remains healthy0.750 ->0.711. The single layer17 Workspace update becomes less visual-dominated over training but remains biased: visual/text mass97.02%/2.98% ->93.64%/6.36%, while normalized update entropy falls0.884 ->0.693. Workspace norm grows80.46 ->151.02 rather than reaching the three-layer final depth's approximately420. The layer17 Workspace visual residual/private-Rep ratio rises0.537 ->2.434. Its Z32 visual-reader entropy remains nearly uniform0.99979 ->0.99971. Crucially, Workspace Text residual/base rises0.194 ->0.293 instead of decaying to the three-layer run's approximately0.09.
- Conclusion: layers5/11 are **removable under retraining** at seed44, but this experiment does not establish that they are inactive inside the trained three-layer model. It jointly removes their Workspace updates and direct visual writes, while allowing layer17 to compensate: the last-window layer17 Workspace residual/private-Rep ratio rises from1.038 in the three-layer model to2.434 in layer17-only; the original layer11 ratio2.080 also proves that branch was not dead. The result therefore establishes functional redundancy/non-identifiability, not the causal reason for it. Candidate mechanisms are sequential overwrite of a single Z bank, nearly uniform Z32 readout, repeated visual-dominated updates from the same static question embeddings, and attenuation/compensation of early insert-strip writes. Same-checkpoint path interventions are required before rejecting multi-stage coordination.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_dynamic_prompt_full_workspace_17only_z32_d1024_blocks1_private_p20_private_s8_seed44_20260830`; checkpoint `checkpoints/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`; evaluation `eval_test/epoch_3` and `eval_test_epoch_3.log`.

### 2026-08-30 - slake_full_workspace_path_interventions_seed44_20260830

- Commit/config: commit `0b3d5ec`; six inference-only interventions reuse the exact trained three-layer Full Workspace checkpoint and its fixed official SLAKE Test predictions. No weight, input, decoding setting or checkpoint changes. The normal reference is **78.3668** Overall from `slake_dynamic_prompt_full_workspace_z32_d1024_blocks3_private_p20_private_s8_seed44_20260830`.
- Dataset and split: official SLAKE test.json, 2,094 questions: 836 CLOSED / 1,258 OPEN, 267 KVQA / 1,827 VQA, 1,061 EN / 1,033 ZH.
- Seed / data seed: 44 / 42; inference interventions only, with no retraining.
- `visual_write_off_l5`: disable only the layer5 Workspace visual residual write after preserving its Z update and all later paths. Overall **78.5578**; CLOSED / OPEN **84.3301 / 74.7218**; KVQA / VQA **63.6704 / 80.7334**; EN / ZH **78.8878 / 78.2188**. Effect versus normal: **+0.1910**, intervention-only/reference-only correct **10/6**, exact McNemar `p=0.4545`.
- `visual_write_off_l11`: disable only the layer11 Workspace visual residual write. Overall **78.3190**; CLOSED / OPEN **84.3301 / 74.3243**; KVQA / VQA **63.6704 / 80.4598**; EN / ZH **78.7936 / 77.8316**. Effect **-0.0478**, exclusive correct **19/20**, `p=1.0`.
- `visual_write_off_l5_l11`: disable both early direct Workspace visual writes while preserving both Z updates and the layer17 write. Overall **78.0802**; CLOSED / OPEN **84.3301 / 73.9269**; KVQA / VQA **63.2959 / 80.2408**; EN / ZH **78.5108 / 77.6379**. Effect **-0.2865**, exclusive correct **16/22**, `p=0.4177`.
- `workspace_update_off_l5`: bypass only the layer5 Workspace update while retaining the layer5 visual reader/write over the incoming Z and all later paths. Overall **78.5578**; CLOSED / OPEN **84.4498 / 74.6423**; KVQA / VQA **64.0449 / 80.6787**; EN / ZH **78.8878 / 78.2188**. Effect **+0.1910**, exclusive correct **7/3**, `p=0.3438`.
- `workspace_update_off_l11`: bypass only the layer11 Workspace update. Overall **78.5100**; CLOSED / OPEN **84.0909 / 74.8013**; KVQA / VQA **64.0449 / 80.6240**; EN / ZH **78.6993 / 78.3156**. Effect **+0.1433**, exclusive correct **8/5**, `p=0.5811`.
- `workspace_update_off_l5_l11`: bypass both early Z updates while preserving the direct visual readers/writes and the complete layer17 Workspace path. Overall **78.4145**; CLOSED / OPEN **84.8086 / 74.1653**; KVQA / VQA **63.2959 / 80.6240**; EN / ZH **78.5108 / 78.3156**. Effect **+0.0478**, exclusive correct **20/19**, `p=1.0`.
- Diagnostic scale intervention: normal-like visual-write interventions retain Workspace text-memory norm near **493**. Bypassing layer11, layer5 or both early updates changes that norm to **328.26 / 349.81 / 180.78**, respectively, while Overall remains statistically unchanged. Workspace Text-reader residual/base is **0.0892** for normal-like runs and **0.0896 / 0.0788 / 0.0711** for the three update-bypass runs. Its Z32 attention remains effectively uniform (`entropy_norm` approximately 1.0).
- Diagnostic limitation: `workspace_debug_means` captured only final Text-reader metrics. The intended per-layer `workspace_transition_*` LayerNorm-cosine and visual-delta cosine metrics are absent from the saved comparison, so this suite cannot directly distinguish repeated information from overwritten or cancelling layer updates. This logging gap does not affect the intervention configurations, predictions or paired scores.
- Conclusion: the layer5 and layer11 **Z updates are causally dispensable in the already-trained three-layer checkpoint**, not merely removable after retraining. They strongly alter Workspace magnitude/history but add no identifiable accuracy, consistent with layer17 overwrite plus scale-insensitive LayerNorm and near-uniform final Z readout. The two early direct visual writes are also individually dispensable; disabling both produces only a small nonsignificant `-0.2865`, leaving weak joint contribution/co-adaptation possible but unproven. Do not claim the modules are numerically dead: claim that their learned updates/writes contain no indispensable task information under these controlled interventions.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_full_workspace_path_interventions_seed44_20260830`; manifest `intervention_manifest.tsv`; per-variant predictions/summaries under the six named subdirectories; aggregate paired results `workspace_path_comparison.tsv` and `workspace_path_comparison.json`.

### 2026-08-30 - slake_dynamic_prompt_full_workspace_17only_z32_d1024_blocks1_private_p20_private_s20_seed44_20260830

- Commit/config: commit `7b3f00c`; exact layer17-only Full Workspace configuration with the sole controlled change `private visual S / inserted Rep tokens 8 -> 20`. Workspace remains Z32x1024 with one full-token CA/Self-Attention/FFN4096 Block, P20 and both text readers are unchanged, and all learning rates/data order remain matched.
- Dataset and split: SLAKE train.json for3 epochs; official test.json with2,094 questions evaluated once at epoch3.
- Seed / data seed:44 /42.
- Official Test Overall: **78.22** (1,638/2,094 correct).
- CLOSED / OPEN: **82.78 /75.20**.
- KVQA / VQA: **62.92 /80.46**.
- EN / ZH: **79.17 /77.25**.
- Trainable parameters: **34,908,160**, exactly12,288 above S8 because only12 additional1024-dimensional private Rep parameters are introduced.
- Training:3 epochs,924 optimizer steps, runtime4,696s, reported train loss3.193.
- Paired effect versus exact S8+Z32 layer17-only reference: **-0.1433 Overall**, with77 S20-only and80 S8-only correct questions, exact McNemar `p=0.8732`. CLOSED changes84.57 ->82.78 (**-1.7943**), exclusive correct21/36, `p=0.0627`; OPEN changes74.24 ->75.20 (**+0.9539**), exclusive correct56/44, `p=0.2713`. KVQA has identical168 correct with12/12 churn; VQA is-0.1642 with65/68, `p=0.8624`; EN has identical840 correct with31/31 churn; ZH is-0.2904 with46/49, `p=0.8376`.
- Mechanism comparison, first15 -> last15 diagnostic means. S20 private Rep/input grows0.727 ->1.829 versus S8 0.407 ->1.418, but frozen Visual Block output/input remains effectively identical at1.163 versus1.164. Private Visual CA entropy hardens much further0.497 ->0.165 versus S8 0.775 ->0.361, while its visual-memory mass falls31.65% ->27.00% versus S8 43.15% ->42.67%; the extra queries become more selective but more text-dominated. Workspace visual residual/private-Rep grows1.073 ->2.931 versus S8 0.537 ->2.434, while its Z32 read entropy remains uniform at0.9997. Sparse late gradient remains healthy0.0631 versus S8 0.0668, but Workspace late gradient falls0.711 ->0.442 and Workspace Text residual/base falls from the S8 last-window0.2928 to S20 0.1402.
- Evaluation timing: TTFT mean0.067927s, weighted TPOT0.020225s/token,49.444 decode tokens/s, request mean0.117485s. Timing is descriptive because runs were evaluated in separate runtime sessions.
- Conclusion: reject the hypothesis that8 private visual Rep positions are the current expression-capacity bottleneck. Expanding to20 makes the visual path stronger and more selective and changes157 question outcomes, so the branch is neither gradient-dead nor functionally inert. It nevertheless produces no net accuracy and shifts capability from CLOSED toward OPEN while suppressing the Workspace Text contribution. The supported diagnosis is **active but non-complementary visual writing / cross-branch compensation**, not “the visual side does nothing.” Per the pre-registered stop rule, do not run the combined S20+Z8 training experiment. Test final visual and text path necessity with same-checkpoint inference interventions before another retraining change.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_dynamic_prompt_full_workspace_17only_z32_d1024_blocks1_private_p20_private_s20_seed44_20260830`; checkpoint `checkpoints/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`; evaluation `eval_test/epoch_3`; paired comparison `eval_test/workspace_path_comparison.json` and `.tsv`.

### 2026-08-30 - slake_17only_final_path_interventions_seed44_20260830

- Commit/config: commit `c24940c`; four inference-only interventions reuse the exact trained `slake_dynamic_prompt_full_workspace_17only_z32_d1024_blocks1_private_p20_private_s8_seed44_20260830` checkpoint and its fixed official SLAKE Test predictions. No training, weight, input, decoding or checkpoint change is involved. Disabled paths are still computed for diagnostics and are zeroed only at their final forward write.
- Dataset and split: official SLAKE test.json, 2,094 questions: 836 CLOSED / 1,258 OPEN, 267 KVQA / 1,827 VQA, 1,061 EN / 1,033 ZH.
- Seed / data seed: 44 / 42; inference interventions only.
- Reference: layer17-only S8+Z32 Overall **78.3668**; CLOSED / OPEN **84.57 / 74.24**; KVQA / VQA **62.92 / 80.62**; EN / ZH **79.17 / 77.54**.
- `workspace_visual_off_l17`: preserve the Workspace update, private visual Rep insertion and Workspace Text reader, but zero only the layer17 Workspace visual residual. Overall **78.0802**; CLOSED / OPEN **84.9282 / 73.5294**; KVQA / VQA **62.1723 / 80.4050**; EN / ZH **78.6051 / 77.5411**. Effect versus reference **-0.2865**, intervention-only/reference-only correct **21/27**, exact McNemar `p=0.4709`.
- `all_visual_rep_off_l17`: preserve the Workspace update and Workspace Text reader, but disable both private and Workspace Rep insertion into visual Block17. Overall **77.8415**; CLOSED / OPEN **84.8086 / 73.2114**; KVQA / VQA **61.0487 / 80.2956**; EN / ZH **78.4166 / 77.2507**. Effect **-0.5253**, exclusive correct **14/25**, `p=0.1081`.
- `workspace_text_off`: preserve the complete private and Workspace visual paths, but zero the Workspace Text residual at the LLM prompt interface. Overall **76.3610**; CLOSED / OPEN **83.4928 / 71.6216**; KVQA / VQA **61.4232 / 78.5441**; EN / ZH **78.1338 / 74.5402**. Effect **-2.0057**, exclusive correct **56/98**, exact McNemar `p=0.0008935`.
- `workspace_visual_text_off`: preserve the private visual Rep path and Workspace update, but zero both Workspace visual and Workspace Text residual writes. Overall **76.2178**; CLOSED / OPEN **83.1340 / 71.6216**; KVQA / VQA **61.4232 / 78.3799**; EN / ZH **78.1338 / 74.2498**. Effect **-2.1490**, exclusive correct **56/101**, exact McNemar `p=0.0004104`.
- Diagnostics/causal boundary: disabling all added visual Rep writes is a small nonsignificant change, whereas disabling the Workspace Text write causes a reproducible approximately2-point loss, especially on OPEN and Chinese questions. The useful Workspace output is therefore routed primarily through the LLM prompt interface rather than through direct Rep insertion into visual Block17. This does **not** show that visual information is unnecessary: `all_visual_rep_off_l17` still lets the Workspace update read the current visual tokens, and its resulting Z still conditions the Workspace Text residual; the frozen VLM's ordinary visual tokens also remain unchanged.
- Conclusion: direct visual writing is active but not causally indispensable at this checkpoint, and increasing private Rep capacity cannot repair that lack of complementarity. The current performance core is `multimodal layer17 Workspace update -> Workspace Text residual -> LLM prompt`. Before retraining or shrinking the model, the next decisive same-checkpoint control must remove or sample-mismatch only the visual Memory used by the Workspace update while preserving its Text reader. That separates a genuinely visual-conditioned dynamic prompt from a high-capacity text-conditioned prompt. No additional Rep-count sweep is justified.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_17only_final_path_interventions_seed44_20260830`; manifest `intervention_manifest.tsv`; per-variant predictions and logs under `workspace_visual_off_l17`, `all_visual_rep_off_l17`, `workspace_text_off` and `workspace_visual_text_off`; aggregate paired results `workspace_path_comparison.tsv` and `workspace_path_comparison.json`.

### 2026-08-31 - slake_directional_concat_workspace_z10_d1024_l17_private_p20_s8_seed44_20260830

- Commit/config: commit `1e65bbe`; Directional Concat Workspace uses only visual layer17. Full question embedding tokens are attention-pooled into `Q10x1024`, which performs one standard CA1024/16 over the complete layer17 visual tokens as K/V to form shared `Z10`. A zero-output-initialized `1024->1024` MLP maps Z to ten visual Workspace tokens anchored by `A_v10`, concatenated with private `S8` before one insert/block/strip pass. A separate zero-output-initialized `1024->2560` MLP maps the same Z to ten LLM Workspace tokens anchored by `A_t10`, concatenated after private `P20` to form Prompt30. The old Private Text CA, Private Visual CA, Workspace update Block, Workspace Visual Reader and Workspace Text Reader are absent.
- Dataset and split: SLAKE train.json for3 epochs; official test.json with2,094 questions evaluated once at epoch3.
- Seed / data seed:44 /42.
- Controlled change: replace the `34,895,872`-parameter layer17-only Full Workspace `S8+Z32` architecture with the agreed directional single-CA and explicit token-concat architecture; preserve frozen base VLM, layer17 location, private `P20/S8`, data order, epoch count and learning rates `P/A_t=0.3`, `S8=3e-5`, shared Workspace `1e-4`.
- Official Test Overall: **77.17** (1,616/2,094 correct).
- CLOSED / OPEN: **82.89 /73.37**.
- KVQA / VQA: **61.05 /79.53**.
- EN / ZH: **78.32 /75.99**.
- Trainable parameters: **12,726,784**: Prompt group76,800, private visual S8 8,192, shared Directional Workspace12,641,792. This is22,169,088 / **63.53%** fewer parameters than the34.90M layer17-only reference.
- Training/runtime:3 epochs,924 optimizer steps, runtime4,715.40s, reported train loss3.6238. Runtime is effectively unchanged from the34.90M reference's4,705.84s because full visual-token CA and the frozen backbone dominate; parameter reduction did not produce training acceleration. Evaluation TTFT mean0.066464s, weighted TPOT0.019955s/token and50.113 decode tokens/s.
- Paired effect versus the exact layer17-only Full Workspace78.3668 reference: **-1.1939 Overall**, with77 Directional-only and102 reference-only correct questions, exact McNemar `p=0.07254`. The loss is directionally consistent across every subgroup: CLOSED-1.67, OPEN-0.87, KVQA-1.87, VQA-1.09, EN-0.85 and ZH-1.55. It is a clear one-seed downward trend but does not cross the conventional paired `p<0.05` threshold.
- Paired effect versus Static Prompt Tuning seed44 74.40: **+2.7698 Overall**, with139 Directional-only and81 Static-only correct questions, exact McNemar `p=0.0001118`. The shared multimodal route therefore retains substantial task value and cannot be reduced to the extra ten static prompt positions.
- Diagnostics over47 rows, steps0..920: shared Workspace gradient remains clipped near1.0 from the first15 to last15 windows, while private visual gradient is stable0.01776 ->0.01740. Text pooling entropy decreases0.9196 ->0.8275, but final evaluation still averages0.8630. The visual CA output/query norm ratio rises2.10 ->2.53 in training and is3.35 in evaluation, so Z remains visual-dominated despite text-derived queries. Z slot pairwise cosine stays very high0.970 ->0.943 and averages0.941 at evaluation, indicating weak slot specialization. Text dynamic delta/anchor grows0.330 ->0.531 and averages0.505 at evaluation; visual dynamic delta/anchor grows15.98 ->28.66 and averages28.17. Visual Prompt/input grows0.192 ->0.337 while frozen Visual Block output/input remains unchanged1.164 ->1.163. The implementation is active, but its shared slots are correlated and both output writes become strong rather than bounded residuals.
- Diagnostic limitation: training-time `workspace_visual_attention_entropy_norm` is finite in only14/47 rows because padded probabilities are multiplied to zero before applying `log`, producing diagnostic-only `0*log(0)` NaNs. Evaluation batches produce the finite0.7592 mean. This logging defect does not enter the forward result or loss, but must be fixed before relying on the training entropy trend.
- Conclusion: as the next high-score architecture this run misses the target; the old34.90M layer17-only Workspace remains the SLAKE performance reference. As a compact architecture it is nevertheless a strong Pareto point, preserving a statistically significant+2.77 gain over Static Prompt with63.5% fewer parameters than the old Workspace for only-1.19 points. The likely performance bottleneck is not insufficient module activity but non-complementary control: text-pooled slots remain highly correlated, the visual cross update dominates their query content, and the added ten LLM Workspace tokens become a large second prompt bank. Before adding capacity back, use same-checkpoint scaling/disable controls to separate harmful text write magnitude, visual write magnitude and collapsed Z content; do not rerun an unchanged seed.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_directional_concat_workspace_z10_d1024_l17_private_p20_s8_seed44_20260830`; checkpoint `checkpoints/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`; evaluation `eval_test/epoch_3` and `eval_test_epoch_3.log`.

### 2026-08-31 - slake_directional_concat_delta_interventions_seed44_20260831

- Commit/config: commit `05a7ef2`; four inference-only controls reuse the exact Directional Concat Workspace seed44 epoch3 checkpoint and its fixed **77.1729** official-Test predictions. All weights, inputs, decoding settings, `P20+A_t10`, `S8+A_v10`, Prompt30, 18 visual insertion tokens, masks, positions and token counts remain fixed. Only the text or visual `MLP(Z)` dynamic delta is multiplied by `0` or `0.5`; anchors remain present.
- Dataset and split: official SLAKE test.json, 2,094 questions: 836 CLOSED / 1,258 OPEN, 267 KVQA / 1,827 VQA, 1,061 EN / 1,033 ZH.
- Seed / data seed: 44 / 42; same-checkpoint inference interventions with no retraining.
- Reference scale `text=1, visual=1`: Overall **77.17**; CLOSED / OPEN **82.89 / 73.37**; KVQA / VQA **61.05 / 79.53**; EN / ZH **78.32 / 75.99**.
- `text_delta_half`: Overall **76.03**; CLOSED / OPEN **82.66 / 71.62**; KVQA / VQA **59.93 / 78.38**; EN / ZH **77.38 / 74.64**. Effect versus reference **-1.1461**, intervention-only/reference-only correct **26/50**, exact McNemar `p=0.007905`. The effective text delta/anchor ratio is reduced from `0.5045` to `0.2523` while the raw delta remains unchanged.
- `text_delta_off`: Overall **74.26**; CLOSED / OPEN **82.06 / 69.08**; KVQA / VQA **57.68 / 76.68**; EN / ZH **75.97 / 72.51**. Effect **-2.9131**, exclusive correct **38/99**, exact McNemar `p=1.8779e-7`. The loss is concentrated beyond CLOSED questions: OPEN drops **4.29**, KVQA **3.37**, VQA **2.85** and Chinese **3.48** points relative to the reference.
- `visual_delta_half`: Overall **77.22**; CLOSED / OPEN **82.89 / 73.45**; KVQA / VQA **61.42 / 79.53**; EN / ZH **78.23 / 76.19**. Effect **+0.0478**, exclusive correct **7/6**, exact McNemar `p=1.0`. The effective visual delta/anchor ratio is halved from `28.1670` to `14.0835`.
- `visual_delta_off`: Overall **77.13**; CLOSED / OPEN **82.66 / 73.45**; KVQA / VQA **60.30 / 79.58**; EN / ZH **78.13 / 76.09**. Effect **-0.0478**, exclusive correct **17/18**, exact McNemar `p=1.0`. The dynamic visual delta and its `28.1670x` anchor ratio are reduced exactly to zero; private `S8`, static `A_v10`, the visual Block17 insertion interface and the visually conditioned Z-to-text path remain active.
- Diagnostics/control audit: all four controls report anchors and token counts preserved. Raw Z and readout statistics are identical across variants: cross-delta/query `3.3549`, Z slot pairwise cosine `0.9410`, text pooling entropy `0.8630`, visual attention entropy `0.7592`, raw text delta norm `85.7698` and raw visual delta norm `18.2963`. This confirms that only the selected final write magnitude changes. Timing differences are treated as uncontrolled runtime noise because computation is not removed.
- Conclusion: reject the hypothesis that the Directional model underperforms because its text write is too strong. Full-strength Z-to-text writing is monotonically and significantly better than half or zero, supplies **2.91 points** over the anchor-only text interface, and contributes especially to OPEN/KVQA/Chinese performance. Conversely, the learned Z-to-visual dynamic write is causally dispensable at this checkpoint despite its huge norm: half and zero scales are statistically identical to the reference. This does not yet eliminate the complete visual insertion branch because `S8+A_v10` remains. The remaining gap to the 78.37 Full Workspace reference should be sought in Z construction/slot diversity or text-side transformation capacity, not by damping either output; do not run a text-scale sweep.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_directional_concat_delta_interventions_seed44_20260831`; manifest `intervention_manifest.tsv`; per-variant predictions and summaries under `text_delta_half`, `text_delta_off`, `visual_delta_half` and `visual_delta_off`; aggregate paired results `workspace_path_comparison.tsv` and `workspace_path_comparison.json`.

### 2026-08-31 - slake_directional_concat_visual_memory_mismatch_seed44_20260831

- Commit/config: commit `c4e0b7b`; inference-only causal control reusing the exact Directional Concat Workspace seed44 epoch3 checkpoint and its fixed **77.1729** official-Test reference. The original image still follows the complete frozen VLM path unchanged. Only the layer17 visual K/V read by the Directional CA is replaced with the previous distinct image's cached visual Memory; question-derived Q10, all anchors, weights, token counts, positions and decoding settings remain unchanged.
- Dataset and split: official SLAKE test.json, all 2,094 questions. Three excluded timing warmups prime the cache with natural images; the run audits that all **2,094/2,094** scored samples receive K/V from a different image while retaining their correct original image input.
- Seed / data seed: 44 / 42; same-checkpoint intervention with no retraining.
- Controlled change: matched current-image Directional-CA visual K/V -> previous-distinct-image visual K/V. This intervenes only on the sample-conditioned `visual Memory -> Z -> dynamic Prompt` route and does not corrupt the frozen VLM's native visual tokens.
- Official Test Overall: **76.41** (1,600/2,094), versus matched-Memory **77.17** (1,616/2,094): **-0.7641** point.
- CLOSED / OPEN: **82.18 /72.58**, changes **-0.72 /-0.80** from 82.89 /73.37.
- KVQA / VQA: **60.67 /78.71**, changes **-0.37 /-0.82** from 61.05 /79.53.
- EN / ZH: **77.47 /75.31**, changes **-0.85 /-0.68** from 78.32 /75.99.
- Paired test: mismatch-only/reference-only correct counts are **10/26**; exact McNemar `p=0.01133`. Predictions lose a statistically significant net16 correct answers under visual-Memory mismatch.
- Parameter/runtime note: no parameter or training change; the reused model has **12,726,784** trainable parameters. Evaluation TTFT mean0.066899s, weighted TPOT0.019606s/token,51.004 decode tokens/s and request mean0.118297s; timing is descriptive only.
- Intervention audit/diagnostics: `original_image_input_unchanged=True`, `intervention_scope=directional_ca_visual_kv_only`, `anchors_preserved=True`, `token_count_preserved=True` and `visual_memory_mismatch_audit_pass=True`. Mismatched source Memory remains highly similar to the natural source (`cosine=0.9163`), while aggregate Z statistics barely move: slot cosine0.9402, cross-delta/query3.3289 and text delta/anchor0.5062, versus reference0.9410/3.3549/0.5045.
- Conclusion: the compact Directional model is not merely question-conditioned Prompt Tuning. Even though the frozen VLM still receives the correct image and the mismatched medical visual Memories are highly correlated, corrupting only the current-image K/V used to build Z causes a significant0.76-point loss. This establishes a causal but modest image-specific contribution through `visual K/V -> Z -> LLM Prompt`. It does not revive the causally dispensable Z-to-visual dynamic write, prove that visual-encoder tuning is necessary, or attribute the full2.77-point gain over Static Prompt to image conditioning. The result materially strengthens the dynamic multimodal Prompt route while leaving cross-dataset performance and efficiency as its remaining publication risks.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_directional_concat_visual_memory_mismatch_seed44_20260831`; predictions/summary under `visual_kv_previous_distinct_image`; aggregate paired result `workspace_path_comparison.json`; audit manifest `intervention_manifest.tsv`.

### 2026-08-31 - pathvqa_directional_concat_workspace_text_dynamic_only_z10_d1024_l17_private_p20_s8_seed44_20260831

- Commit/config: commit `dbb5771`; compact Directional Concat Workspace retaining learnable private text P20, private visual S8, static visual anchor A_v10, static text anchor A_t10, full-question attention-pooled Q10, layer17 full visual K/V and Directional CA1024/16 producing Z10. Z continues through the zero-initialized text projection into ten LLM Prompt tokens, while the causally dispensable `Z -> visual dynamic MLP` is not instantiated. The visual block still receives static `S8 + A_v10` once and immediately strips all18 tokens after layer17.
- Dataset and split: PathVQA official validation, all6,259 questions and832 image clusters; fixed epoch3 protocol, no Test evaluation.
- Seed / data seed: 44 / 42.
- Controlled change: first PathVQA transfer of the compact Directional model, with only the2,101,248-parameter visual dynamic projection removed from the12,726,784-parameter SLAKE Directional design. P20/A_t10/Q10/visual K/V/Z10/text dynamic write and the complete static visual insertion interface are preserved.
- Validation Overall: **59.5782**; image-clustered95% bootstrap CI **[58.1453,60.9459]**.
- Yes/No / Free-form: **91.5520 /27.6962**.
- Per question type: how11.6279, other7.1429, what22.8022, when7.6923, where65.7702, why4.7619, yes/no91.5520; Free-form question-type macro19.9662.
- Trainable parameters: **10,625,536** total = soft Prompt76,800 + private visual S8,192 + shared Directional/Text modules10,540,544. This is2,101,248 fewer than the original Directional model (-16.51%),86.18% fewer than76,896,256-parameter Full Workspace, and1.501x the7,077,888-parameter full-model Attention LoRA-r8.
- Training: Prompt LR0.3, sparse visual LR3e-5, Directional Workspace LR1e-4, effective batch32,3 epochs; runtime6,510.4s,1,845 steps and train loss11.0995. All requested modules passed the exact optimizer-group and parameter-count audits.
- Diagnostics: Validation means show Z10 slot pairwise cosine0.7483, text pooling normalized entropy0.7723, visual attention normalized entropy0.6202, Cross-Attention delta/query1.3312, text dynamic delta/anchor0.4823 and Z norm27.6647. Static visual insertion is audited active while all visual dynamic-write diagnostics are exactly zero. The final training row remains finite and active: shared Workspace grad norm0.9999, sparse visual grad norm0.00858, text delta/anchor0.5613 and slot cosine0.8945.
- Versus full-model Attention LoRA-r8:59.5782 versus59.3386, only **+0.2397** Overall or15 net correct answers. Current-only/LoRA-only correct counts are336/321, exact McNemar `p=0.5850`, and image-clustered paired delta95% CI is **[-0.5998,+1.1376]**. Free-form is+1.1168 (246/211,`p=0.1116`) while Yes/No is-0.6400 (90/110,`p=0.1790`). The method significantly improves `what` by+3.0220 (`p=5.42e-5`) but significantly loses `where` by-9.5355 (`p=4.32e-5`). It statistically ties LoRA and must not be described as a significant win.
- Versus76.90M Full Workspace: **+0.1278** Overall with323/315 exclusive correct, `p=0.7817`, paired clustered CI[-0.6734,+0.9807]. It preserves statistically indistinguishable accuracy with7.24x fewer parameters, trading+0.9280 Yes/No for-0.6701 Free-form.
- Versus57.5172 single-pass P20+Dynamic-CA+Sparse-Visual baseline: **+2.0610** Overall with382/253 exclusive correct, exact McNemar `p=3.46e-7`, and paired clustered CI **[+1.2862,+2.8909]**. Gains are independently significant on Yes/No (+1.8240,`p=0.000188`) and Free-form (+2.2974,`p=0.000426`).
- Evaluation timing: TTFT mean0.05167s, weighted TPOT0.019871s/token,50.324 decode tokens/s and request mean0.10096s. The Dynamic Prompt timing record counts prepended Prompt positions in `generated_tokens`, so only the explicit latency fields should be used; do not compare its aggregate generated-token throughput directly with LoRA.
- Conclusion: the pre-registered numerical survival rule is met because Overall narrowly exceeds59.3386 without a Free-form decline. The defensible result is not that the method beats LoRA, but that question-conditioned Directional Prompting significantly improves the prior joint baseline and compresses Full Workspace by86.18% without measurable loss. This establishes a strong new Pareto architecture and justifies retaining the route, while the1.50x parameter cost and nonsignificant LoRA difference remain open efficiency risks. Stop unconstrained architecture search; next evidence must be replication and question/image-conditioning mechanism controls rather than another structural redesign.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_directional_concat_workspace_text_dynamic_only_z10_d1024_l17_private_p20_s8_seed44_20260831`; selected checkpoint `checkpoints/epoch_3`; Validation summary/predictions under `eval_validation/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`.

### PathVQA Yes/No Class-Balance Audit

Correction (2026-08-29): the two `shared_s_memory_main_merger` experiments above did not test the intended raw shared-S architecture. Their implementation captured the sample-conditioned Rep tokens after visual block17, mapped those outputs through `visual.merger`, and fed the result back as a third Text-CA Memory. They therefore reject only a final-anchor Rep feedback shortcut. They do not reject mapping the original, unconditioned shared parameter bank `S` into the LLM prompt space. Two corrected seed44 experiments are pending: (1) retain independent P20 and add a separate zero-initialized CA128 residual over `visual.merger(raw S)` while leaving the winning visual/question Dynamic CA unchanged; (2) remove independent P/P0 entirely and use the two native `visual.merger(raw S)` outputs directly as the prompt and visual/question CA queries. Neither corrected method reads any Rep output from layers5/11/17.

| Method | Yes count | Yes accuracy | No count | No accuracy | Class gap |
|---|---:|---:|---:|---:|---:|
| Frozen Base | 1,816 | 53.30 | 1,546 | 83.83 | 30.53 |
| Earlier 128-slot MMRL seed44 | 1,816 | 80.62 | 1,546 | 84.86 | 4.24 |
| Minimal MMRL Relation0 seed44 | 1,816 | 69.11 | 1,546 | 90.88 | 21.77 |
| Minimal MMRL Relation0.05 seed44 | 1,816 | 79.68 | 1,546 | 86.03 | 6.35 |
| Visual LoRA-r128 seed44 | 1,816 | 83.65 | 1,546 | 89.39 | 5.74 |
| Static Prompt Tuning seed44 | 1,816 | 91.30 | 1,546 | 89.20 | 2.10 |
| Dynamic Multimodal Prompt seed44 | 1,816 | 93.72 | 1,546 | 85.25 | 8.47 |

The aggregate Yes/No score hides a severe Base bias toward `no`. MMRL removes most of this imbalance and therefore does not obtain82.57 by collapsing to one class. It nevertheless trails the all24-layer LoRA run by3.03 points on `yes` and4.53 points on `no`. Same-question paired exact McNemar tests reject a tie for this unmatched comparison: on `yes`, MMRL-only/LoRA-only correct counts are127/182 (`p=0.0021`); on `no`,64/134 (`p=7.29e-7`). These statistics remain valid for the completed models but cannot establish a scope-matched architectural advantage because MMRL acts on visual layers17-24 while this LoRA acts on all24 layers.

Correction (2026-08-27): the original `MMRL seed44` class row above refers to the earlier 128-slot47.30 run. The two minimal-MMRL rows were added from their own stored comparison files and are the correct class breakdowns for the clean Relation experiment. They show that Relation's binary gain is primarily calibration of affirmative answers rather than a uniform visual-accuracy increase.

## Rejected / Superseded Directions

- DeepStack residual injection: large regression to68.53.
- Mixed Cross-Relation and Cross-Relation-only: no improvement over the clean reference.
- Reverse assignment and all dynamic-query reversal variants: 61.70-70.96, all below reference.
- Competitive and dual-softmax visual assignment: attention remained nearly uniform.
- Balanced text-guided fusion: slot collapse and70.49.
- Alpha gate/Relation weighting: no stable multi-seed gain.
- Learned 128-slot Attention Pooling: no mean gain over Mean Pooling on SLAKE.

These results remain useful negative evidence and should not be rerun unless a new hypothesis specifically addresses the observed failure mechanism.

## Pending Experiments

1. Fair CA replacement: separately normalize Q, visual memory, and text memory before the equal-parameter Concat-MLP; run seed45 only.
2. Add a supplementary semantic metric or blinded manual sample for PathVQA Free-form answers while retaining normalized exact-match as the official primary metric.
3. Confirm the clean PathVQA Relation gain on one additional seed before making a cross-seed claim; the seed44 paired result is already statistically clear.
4. Final comparison table: Base VLM, Visual LoRA, Static Prompt Tuning, nearest visual prompt/adapter baseline, and MMRL.

## Update Template

```markdown
### YYYY-MM-DD - experiment_name

- Commit/config:
- Dataset and split:
- Seed / data seed:
- Controlled change:
- Overall:
- CLOSED / OPEN:
- KVQA / VQA:
- EN / ZH:
- Trainable parameters:
- Runtime:
- Diagnostics:
- Conclusion:
- Output/log path:
```

### 2026-08-31 - pathvqa_directional_concat_conditioning_mismatch_seed44_20260831_1

- Commit/config: inference controls and strict audits at `f1c12b7`; fixed trained checkpoint `pathvqa_directional_concat_workspace_text_dynamic_only_z10_d1024_l17_private_p20_s8_seed44_20260831/checkpoints/epoch_3`, 10,625,536 trainable parameters during its original training. No retraining occurred for either control.
- Dataset and split: PathVQA full Validation, 6,259 questions grouped into 832 decoded-image clusters.
- Seed / data seed: checkpoint seed44 / data seed42; paired bootstrap seed42 with10,000 iterations.
- Controlled changes: the correct image and question remain on the complete native VLM path. `question_q_previous_distinct` changes only the Directional CA `Q10` to the previous distinct question's pooled query while retaining the current visual K/V. `visual_kv_previous_distinct_image` retains the current `Q10` and changes only Directional CA visual K/V to the previous distinct image. Each run uses one excluded priming inference whose question and image both differ from the first scored sample.
- Fixed matched baseline: **59.5782 Overall / 91.5520 Yes/No / 27.6962 Free-form**.
- Question-Q mismatch: **49.9441 Overall / 89.2800 Yes/No / 10.7211 Free-form**, deltas **-9.6341 / -2.2720 / -16.9751**. Mismatch-only/reference-only correct counts are111/714, exact McNemar `p=1.37e-108`; image-clustered paired delta95% CI **[-10.5451,-8.7203]**. Question-type deltas are how-3.1008, other0, what-13.8540, when0, where-42.5428, why-4.7619 and yes/no-2.2720.
- Visual-K/V mismatch: **52.5483 Overall / 86.2720 Yes/No / 18.9215 Free-form**, deltas **-7.0299 / -5.2800 / -8.7747**. Mismatch-only/reference-only correct counts are151/591, exact McNemar `p=2.70e-62`; image-clustered paired delta95% CI **[-7.9508,-6.1191]**. Question-type deltas are how-0.7752, other-7.1429, what-7.4568, when0, where-20.2934, why0 and yes/no-5.2800.
- Intervention audit: both runs preserve original image input, original question input, anchors and token count. Each records exactly6,260 conditioning invocations: one excluded natural prime and **6,259/6,259 mismatched scored samples**. Mode propagation and mismatch audits pass. Mean substituted-source cosine is0.4804 for question `Q10` and0.7613 for visual K/V; therefore the larger Question-Q score loss must not be interpreted as a calibrated importance comparison because the two corruptions have different semantic severity.
- Diagnostics: under Question-Q mismatch, workspace cross-delta/query is1.3313, slot cosine0.7496 and text delta/anchor0.4708. Under visual-K/V mismatch they are1.4749,0.7811 and0.4845. Both corruptions leave a large, active dynamic prefix rather than turning the branch off; their losses establish the necessity of correct cross-modal alignment, not the standalone gain magnitude of either input.
- Conclusion: the compact Directional model is neither static Prompt Tuning nor a question-only/image-only shortcut. Its performance causally depends on matching the current question-derived query with the current image's frozen visual features before writing the LLM prompt. The strongest effect appears on Free-form and spatial `where` questions, directly supporting the paper mechanism of on-demand question-guided visual evidence retrieval. Because mismatched evidence can be actively harmful, the9.63/7.03-point losses cannot be reported as additive module contributions. Together with the prior no-effect dynamic visual-write intervention, these controls support a read-only-vision/write-only-language design; they do not yet remove the remaining static visual prompts or prove that all visual-side calibration is unnecessary.
- Initial failed invocation: `pathvqa_directional_concat_conditioning_mismatch_seed44_20260831` stopped before any model evaluation because a legacy unit test expected the old visual-only scope label. Commit `f1c12b7` restored mode-specific scope reporting; the failed directory contains no experimental predictions and is not a model result.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_directional_concat_conditioning_mismatch_seed44_20260831_1`; paired outputs `conditioning_mismatch_comparison.{json,tsv}`, per-control summaries and predictions under `question_q_previous_distinct/` and `visual_kv_previous_distinct_image/`.

### 2026-09-01 - pathvqa_directional_concat_workspace_text_dynamic_only_z10_d512_l17_private_p20_s8_seed44_20260831

- Commit/config: commit `b7c1003`; exact 512-dimensional compression of the locked Directional Text-Dynamic-Only architecture. P20, static visual `S8+A_v10`, static text anchor A_t10, attention-pooled question Q10, full layer17 visual K/V, Z10, CA16 heads, `Z -> LLM Prompt`, all learning rates and the read-only-vision/write-only-language interface are unchanged. Only the Directional latent width changes from1024 to512: text projection `2560->512`, visual projection `1024->512`, CA operates at512 dimensions and the text output path is `512->512->2560`.
- Dataset and split: PathVQA official Validation, all6,259 questions and832 image clusters; fixed epoch3 protocol, no Test evaluation.
- Seed / data seed: 44 / 42; paired bootstrap seed42 with10,000 iterations.
- Controlled change: Directional latent width `1024 -> 512`; no slot-count, layer, optimizer, data-order or output-interface change.
- Validation Overall: **58.6835**; image-clustered standalone95% bootstrap CI **[57.1373,60.0827]**.
- Yes/No / Free-form: **90.8480 /26.6114**. Yes-reference / No-reference accuracy is92.4065 /88.9597.
- Per question type: how10.8527, other7.1429, what21.6248, when0.0000, where65.2812, why4.7619, yes/no90.8480; Free-form question-type macro18.2772.
- Trainable parameters: **4,591,616** total = soft Prompt76,800 + private visual S8,192 + shared Directional/Text modules4,506,624. This is6,033,920 / **56.79% fewer** than the10,625,536-parameter D1024 reference and2,486,272 / **35.13% fewer** than the7,077,888-parameter full-model Attention LoRA-r8.
- Training: Prompt LR0.3, sparse visual LR3e-5, Directional LR1e-4, effective batch32,3 epochs and1,845 steps; runtime6,574.16s, reported train loss11.6124. Width compression does not reduce end-to-end training time versus D1024's6,510.4s because the frozen VLM forward/backward path dominates.
- Versus D1024: **-0.8947 Overall**, with D512-only/D1024-only correct counts240/296, exact McNemar `p=0.01744` and image-clustered paired95% CI **[-1.6651,-0.1275]**. The loss is statistically significant but remains inside the pre-registered0.5-1.5-point acceptable compression band. Yes/No changes-0.7040 (90/112,`p=0.1393`) and Free-form-1.0849 (150/184,`p=0.07081`); `what` changes-1.1774 (`p=0.05561`) and `where`-0.4890 (`p=0.9196`). Normalized predictions remain identical on4,505/6,259 questions.
- Versus LoRA-r8: **-0.6551 Overall**, D512-only/LoRA-only correct319/360, exact McNemar `p=0.1247`, paired clustered95% CI **[-1.5418,+0.2234]**. Overall remains statistically tied while D512 uses35.13% fewer parameters. Free-form is effectively equal at+0.0319 (234/233,`p=1.0`) and `what` is significantly better by+1.8446 (`p=0.01479`), but Yes/No is significantly worse by-1.3440 (`p=0.00475`) and `where` by-10.0244 (`p=3.11e-5`). The binary deficit versus LoRA is concentrated on `yes` references (-1.9276,`p=0.000610`) rather than `no` (-0.6369,`p=0.4709`).
- Diagnostics: all requested gradients remain finite and active; final shared Workspace grad is0.9993 and sparse visual grad0.03283. Relative to D1024 validation means, D512 has higher slot cosine0.8011 versus0.7483, more diffuse visual attention entropy0.7557 versus0.6202, weaker Cross-Attention delta/query0.9800 versus1.3312 and weaker text delta/anchor0.3840 versus0.4823. Question-pooling entropy falls0.7723 ->0.5895 and Z norm stays similar26.58 versus27.66. Together with the higher train loss, this is consistent with a real capacity bottleneck and weaker visual-to-prompt transfer, not branch collapse or optimizer failure.
- Evaluation timing: TTFT mean0.052686s, weighted TPOT0.019562s/token,51.119 decode tokens/s and request mean0.104388s. There is no demonstrated latency gain over D1024; timing differences are session noise and the frozen backbone dominates.
- Conclusion: D512 is **not** an accuracy-preserving replacement for D1024; the approximately0.9-point loss is paired-significant, so D1024 remains the primary accuracy configuration. It is nevertheless a valid Pareto model: a56.79% parameter reduction for less than one point, and35.13% fewer trainable parameters than LoRA-r8 while retaining statistically tied Overall and equal Free-form. Do not scan D256/D768 immediately. First decide whether the paper should report D1024 as the main model and D512 as an efficiency ablation; any further slimming must address slot diversity and cross-modal transfer rather than merely reducing width again.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_directional_concat_workspace_text_dynamic_only_z10_d512_l17_private_p20_s8_seed44_20260831`; selected checkpoint `checkpoints/epoch_3`; Validation summary/predictions under `eval_validation/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`; training report `train_report.json`.

### 2026-09-01 - pathvqa_directional_concat_workspace_text_dynamic_only_z10_d768_l17_private_p20_s8_seed44_20260901

- Commit/config: commit `48383be`; locked Directional Text-Dynamic-Only architecture with latent width768. P20, static visual `S8+A_v10`, static text anchor A_t10, attention-pooled Q10, full layer17 visual K/V, Z10, CA16 heads, read-only-vision/write-only-language output, learning rates and training protocol are identical to D256/D512/D1024.
- Dataset and split: PathVQA official Validation, all6,259 questions and832 image clusters; fixed epoch3 protocol, no Test evaluation.
- Seed / data seed: 44 / 42; paired bootstrap seed42 with10,000 iterations.
- Controlled change: Directional latent width `1024 -> 768`; text projection `2560->768`, visual projection `1024->768`, CA768/16 and text output `768->768->2560`. No other architecture, optimizer, data-order or interface change.
- Validation Overall: **59.5622**; image-clustered standalone95% bootstrap CI **[58.0759,60.9533]**.
- Yes/No / Free-form: **91.0400 /28.1749**. Yes-reference / No-reference accuracy is94.1005 /87.3319.
- Per question type: how12.4031, other7.1429, what22.2920, when0.0000, where72.6161, why4.7619, yes/no91.0400; Free-form question-type macro19.8693.
- Trainable parameters: **7,805,184** total = soft Prompt76,800 + private visual S8,192 + shared Directional/Text modules7,720,192. This is2,820,352 / **26.54% fewer** than D1024 and727,296 /10.28% more than full-model Attention LoRA-r8.
- Training: Prompt LR0.3, sparse visual LR3e-5, Directional LR1e-4, effective batch32,3 epochs and1,845 steps; runtime6,440.81s and train loss11.2930. Runtime is not materially different from D1024/D512/D256 because frozen-backbone computation dominates.
- Versus D1024: **-0.0160 Overall**, D768-only/D1024-only correct265/266, exact McNemar `p=1.0` and image-clustered paired95% CI **[-0.7630,+0.7387]**. Free-form changes+0.4786 (185/170,`p=0.4575`) while Yes/No changes-0.5120 (80/96,`p=0.2581`). `where` improves significantly by+6.8460 (51/23,`p=0.001516`), while `what` changes-0.5102 without significance. Normalized predictions remain identical on4,484/6,259 questions. D768 is accuracy-equivalent to D1024, not merely numerically close.
- Versus D512: **+0.8787 Overall**, D768-only/D512-only correct277/222, exact McNemar `p=0.01555` and paired clustered95% CI **[+0.1285,+1.5969]**. Free-form improves significantly by+1.5635 (`p=0.006748`), Yes/No changes only+0.1920 (`p=0.7125`) and `where` improves+7.3350 (`p=0.000358`). The extra width recovers a real open/spatial capability rather than only binary calibration.
- Versus LoRA-r8: **+0.2237 Overall**, D768-only/LoRA-only correct332/318, exact McNemar `p=0.6102` and paired clustered95% CI **[-0.6712,+1.1196]**. Overall is statistically tied. D768 significantly improves Free-form by+1.5954 (`p=0.01967`) and `what` by+2.5118 (`p=0.000904`), while LoRA significantly leads Yes/No by1.1520 (`p=0.01503`); the `where` difference-2.6895 is no longer significant (`p=0.2215`).
- Diagnostics: all gradients remain finite and active; final shared Workspace grad is0.9998. Validation means are slot cosine0.7118, text-pooling entropy0.7472, visual-attention entropy0.7133, Cross-Attention delta/query1.1751, text delta/anchor0.4987 and Z norm24.9050. Relative to D1024, slot diversity and text write strength are preserved while visual attention is moderately more diffuse; relative to D512, slot cosine, attention selectivity and text write all recover. This matches the restored score and rules out a width-independent optimization ceiling.
- Evaluation timing: TTFT mean0.051219s, weighted TPOT0.019662s/token,50.859 decode tokens/s and request mean0.104715s. Timing differences across widths are descriptive runtime noise, not a claimed speedup.
- Conclusion: D768 is the preferred **high-performance configuration**. It removes26.54% of D1024 trainable parameters with no measurable Overall loss, raises Free-form numerically and sharply improves `where`. Against LoRA-r8 it remains Overall-tied but has a significant Free-form/`what` advantage at10.28% more parameters. D1024 is therefore a capacity upper endpoint rather than the best default; D512 remains the below-LoRA-parameter efficiency point.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_directional_concat_workspace_text_dynamic_only_z10_d768_l17_private_p20_s8_seed44_20260901`; selected checkpoint `checkpoints/epoch_3`; Validation under `eval_validation/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`; training report `train_report.json`.

### 2026-09-02 - PathVQA QDPT-D768 multi-seed replication (seeds45-46)

- Exact experiment: `pathvqa_directional_concat_workspace_text_dynamic_only_z10_d768_l17_private_p20_s8`; same locked D768 architecture and training protocol as seed44, with only model/training seed changed. Dataset/data seed remain PathVQA official Validation /42; each evaluation covers all6,259 questions and832 image clusters at epoch3 only.
- Seed45: Overall **58.6835**, standalone image-clustered95% CI **[57.2405,60.0510]**; Yes/No / Free-form **90.3360 /27.1219**; how/other/what/when/where/why **13.1783/7.1429/21.6248/0.0000/68.7042/0.0000**. Trainable parameter audit **7,805,184**; runtime6,473.07s,1,845 steps, train loss11.38585. Diagnostics: slot cosine0.7441, question-pooling entropy0.6951, visual-attention entropy0.5695, Cross-Attention delta/query1.5016, text delta/anchor0.4483 and Z norm32.7412.
- Seed46: Overall **58.7634**, standalone image-clustered95% CI **[57.3452,60.1045]**; Yes/No / Free-form **92.2560 /25.3669**; how/other/what/when/where/why **10.8527/14.2857/20.4082/0.0000/63.0807/4.7619**. Trainable parameter audit **7,805,184**; runtime6,439.31s,1,845 steps, train loss11.17069. Diagnostics: slot cosine0.8830, question-pooling entropy0.8015, visual-attention entropy0.6308, Cross-Attention delta/query1.6430, text delta/anchor0.5208 and Z norm27.7628.
- Three-seed summary (44/45/46): Overall **59.0030 +/- 0.4859** sample standard deviation; Yes/No **91.2107 +/- 0.9709**; Free-form **26.8879 +/- 1.4190**. Seed44's59.5622 is the high endpoint rather than the multi-seed center. Seed46 exchanges lower Free-form for the strongest Yes/No, so seed variation primarily changes capability balance rather than causing global collapse.
- Conclusion: the replication is necessary and not wasted. It replaces a single-seed59.56 claim with a defensible approximately59.00 multi-seed estimate and exposes nontrivial open-answer variance. Final comparisons must use matched QDPT/LoRA seeds or multi-seed means; do not compare seed44 QDPT against future seed45/46 LoRA as if seed were controlled.
- Output paths: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_directional_concat_workspace_text_dynamic_only_z10_d768_l17_private_p20_s8_seed45_20260902` and `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_directional_concat_workspace_text_dynamic_only_z10_d768_l17_private_p20_s8_seed46_20260902`; selected checkpoints `checkpoints/epoch_3`, summaries under `eval_validation/epoch_3`, diagnostics `dynamic_prompt_diagnostics.jsonl` and reports `train_report.json`.

### 2026-09-03 - PathVQA QDPT-D768 direct-visual-Z concatenation (seeds44-46)

- Commit/config: implementation `1aefeb2`, three-seed suite `c4c7247`; `pathvqa_qdpt_d768_question_q10_l17_p20_av10_direct_zv10`. The locked D768 question-Q/visual-KV Directional CA and text path remain unchanged. The Layer17 visual prefix changes from the reference `[S_v8; A_v10]` to `[A_v10; LayerNorm+Linear(Z10)]`, removing the private `S_v8` and directly projecting the shared conditional `Z10` from768 to1024 dimensions. The20-token prefix passes through frozen Visual Block17 once and is then stripped.
- Dataset and split: PathVQA official Validation, all6,259 questions and832 image clusters; only epoch3 is evaluated and Test is not run.
- Seed / data seed: model/training seeds44,45,46 / fixed data and bootstrap seed42.
- Controlled change: direct conditional `Z10` replaces private static `S_v8` in the visual prefix; prompt lengths, D768, Q10, A_v10, P20/A_t10, optimizer, data order and text-side dynamic Prompt path are otherwise fixed.
- Seed44: Overall **59.6741**, image-clustered95% CI **[58.2130,61.0742]**; Yes/No / Free-form **90.8800 /28.5578**; how/other/what/when/where/why **11.6279/14.2857/22.9592/0.0000/71.3936/4.7619**.
- Seed45: Overall **57.9006**, image-clustered95% CI **[56.4549,59.2945]**; Yes/No / Free-form **90.0480 /25.8456**; how/other/what/when/where/why **9.3023/7.1429/21.1931/0.0000/62.5917/4.7619**.
- Seed46: Overall **58.8273**, image-clustered95% CI **[57.3918,60.2021]**; Yes/No / Free-form **90.4960 /27.2495**; how/other/what/when/where/why **10.8527/14.2857/22.1350/7.6923/66.5037/4.7619**.
- Three-seed summary: Overall **58.8007 +/- 0.8870**, Yes/No **90.4747 +/- 0.4164**, Free-form **27.2176 +/- 1.3564** (mean +/- sample standard deviation).
- Matched-seed comparison with retained-static D768 `[S_v8; A_v10]`: Overall deltas are **+0.1119/-0.7829/+0.0639** for seeds44/45/46, with mean delta **-0.2023**. Mean Yes/No changes **-0.7360**, while mean Free-form changes **+0.3297**. Overall variability increases from0.4859 to0.8870. Thus the two positive per-seed differences are negligible and do not compensate for seed45's loss.
- Trainable parameters: **8,585,984** total for every seed = soft Prompt76,800 + shared Directional/direct-Z modules8,509,184. This is780,800 more than the7,805,184-parameter reference D768.
- Evaluation diagnostics: direct visual Z is active rather than bypassed. Across seeds44/45/46, its mean norm is32.82/34.17/32.33, visual-prefix/input ratio0.528/0.549/0.521 and Visual Block output/input ratio1.166/1.169/1.166. Slot pairwise cosine is0.609/0.702/0.762, question-pooling entropy0.698/0.714/0.584, visual-attention entropy0.749/0.755/0.692, CA delta/query1.007/1.132/0.840 and text delta/anchor0.392/0.430/0.391. The direct-Z/static-anchor norm ratio near50x reflects the deliberately tiny A_v10 initialization and must not be interpreted as a50x effect on the image tokens.
- Conclusion: direct `Proj(Z10)` successfully and substantially perturbs Layer17, but stronger conditional visual writing does **not** produce a stable accuracy gain. Compared with the simpler retained-static D768 it loses0.20 points on the matched three-seed mean, costs0.78M additional parameters and nearly doubles Overall seed standard deviation. Together with the question/visual-KV mismatch and no-static-visual controls, this supports the bounded claim that, in the current frozen generative MLLM setting, question conditioning is most useful for post-encoding evidence retrieval and LLM-side interpretation: the frozen encoder retains broadly useful evidence, the static visual Prompt supplies stable domain calibration, and sample-conditioned Z need not rewrite the visual stream. Direct visual-Z concatenation is rejected as the final architecture; this finding must not be generalized to all models or tasks.
- Output paths: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_av10_direct_zv10_seed{44,45,46}_20260902`; selected checkpoints `checkpoints/epoch_3`, summaries under `eval_validation/epoch_3`, diagnostics `dynamic_prompt_diagnostics.jsonl` and reports `train_report.json`.

### 2026-09-01 - pathvqa_directional_concat_workspace_text_dynamic_only_z10_d256_l17_private_p20_s8_seed44_20260901

- Commit/config: commit `48383be`; exact D256 endpoint of the same locked Directional Text-Dynamic-Only width ablation. All non-width settings are identical to D512/D768/D1024.
- Dataset and split: PathVQA official Validation, all6,259 questions and832 image clusters; fixed epoch3 protocol, no Test evaluation.
- Seed / data seed: 44 / 42; paired bootstrap seed42 with10,000 iterations.
- Controlled change: Directional latent width `1024 -> 256`; text projection `2560->256`, visual projection `1024->256`, CA256/16 and text output `256->256->2560`. No other change.
- Validation Overall: **57.1497**; image-clustered standalone95% bootstrap CI **[55.6468,58.5343]**.
- Yes/No / Free-form: **89.4720 /24.9202**. Yes-reference / No-reference accuracy is92.4065 /85.9165.
- Per question type: how10.8527, other7.1429, what20.1334, when0.0000, where61.6137, why4.7619, yes/no89.4720; Free-form question-type macro17.4174.
- Trainable parameters: **2,033,408** total = soft Prompt76,800 + private visual S8,192 + shared Directional/Text modules1,948,416. This is8,592,128 / **80.86% fewer** than D1024 and5,044,480 / **71.27% fewer** than LoRA-r8.
- Training: Prompt LR0.3, sparse visual LR3e-5, Directional LR1e-4, effective batch32,3 epochs and1,845 steps; runtime6,439.22s and train loss11.7079. Width reduction again produces no material training-time reduction.
- Versus D512: **-1.5338 Overall**, D256-only/D512-only correct239/335, exact McNemar `p=7.07e-5` and paired clustered95% CI **[-2.3380,-0.7400]**. Both Free-form (-1.6911,`p=0.00530`) and Yes/No (-1.3760,`p=0.00500`) decline significantly; `what` also falls-1.4914 (`p=0.01767`). Normalized predictions remain identical on4,403/6,259 questions.
- Versus D1024: **-2.4285 Overall**, D256-only/D1024-only correct232/384, exact McNemar `p=9.70e-10` and paired clustered95% CI **[-3.2863,-1.5665]**. Free-form falls-2.7760 (`p=8.68e-6`), Yes/No-2.0800 (`p=3.13e-5`), `what`-2.6688 (`p=3.64e-5`) and `where`-4.1565 (`p=0.1215`). D256 is a clear low-capacity failure point rather than a noisy efficiency tradeoff.
- Diagnostics: training remains numerically healthy; final shared Workspace grad is0.9992 and sparse visual grad0.02060. Validation slot cosine0.6198 is the lowest and therefore does not indicate slot collapse. Instead, visual-attention entropy rises to **0.9743** (near-uniform), Cross-Attention delta/query falls to **0.2704**, text delta/anchor falls to0.2669 and Z norm to17.3946. The failure mechanism is an information bottleneck in the256-dimensional visual K/V projection and weak cross-modal transfer, despite diverse slots and active gradients.
- Evaluation timing: TTFT mean0.051371s, weighted TPOT0.019723s/token,50.702 decode tokens/s and request mean0.098197s. Lower request mean is descriptive only; no controlled speed claim is made.
- Conclusion: D256 establishes the lower capacity boundary. It saves parameters aggressively but significantly harms both binary and open questions, and should appear only as the lowest-width ablation. Do not continue to D128 or add intermediate widths: the fixed four-point table already shows a plateau at768-1024, a tolerable D512 tradeoff and a D256 cliff.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_directional_concat_workspace_text_dynamic_only_z10_d256_l17_private_p20_s8_seed44_20260901`; selected checkpoint `checkpoints/epoch_3`; Validation under `eval_validation/epoch_3`; diagnostics `dynamic_prompt_diagnostics.jsonl`; training report `train_report.json`.

## Provisional Training Resource Observations

### 2026-09-03 - PathVQA unified V20 Layer17 diagnostic

- Exact experiment: `pathvqa_qdpt_d768_question_q10_l17_p20_unified_v20_seed44`; PathVQA official Validation, seed/data seed44/42, epoch3-only full evaluation.
- Intended change: replace the historical two-table `[S_v8; A_v10]` static visual prefix with one `V20 x 1024` table at Layer17, using the Directional/workspace LR1e-4. Q10, D768, full Layer17 visual K/V, P20/A_t10 and the no-dynamic-visual-write policy were intended to remain fixed.
- Result: Overall **56.4291**, image-clustered95% CI **[55.04,57.80]**; Yes/No **89.4400**, Free-form **23.5227**. Relative to the historical seed44 D768 result59.5622 this is -3.1331 Overall, -1.6000 Yes/No and -4.6522 Free-form.
- Trainable parameters: **7,807,232** = soft/text Prompt76,800 + shared Directional/static-visual modules7,730,432. Runtime6,620.40s,1,845 steps and train loss11.29808, essentially equal to the historical train loss11.29295.
- Visual optimization did not collapse or explode. Unified V20 mean norm changes only0.64305 ->0.64980; historical S8 changes0.64033 ->0.64080 and A_v10 changes0.64758 ->0.65534. Thus the loss is not evidence that LR1e-4 directly overtrained V20.
- Initialization audit reveals a confound before any optimizer step: although static text-Prompt and text-anchor initial norms match exactly, question-query norm changes5.46447 ->5.15116, question-pooling entropy0.94745 ->0.95912 and workspace slot cosine0.85547 ->0.91016. The visual Prompt parameters are initialized before the question projection and Directional CA; changing18 sampled rows across two tensors into20 rows in one tensor advances the global RNG stream and changes downstream cross-modal initialization. The run therefore does **not** isolate prefix unification or token count.
- Conclusion: do not use this score to reject a unified static visual Prompt, and do not compare Layer18/multi-layer variants against the historical Layer17 result. First decouple module initialization RNG or otherwise guarantee identical downstream initialization; then rerun the unified Layer17 control before any layer sensitivity experiment.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_unified_v20_seed44_20260903_2`; checkpoint `checkpoints/epoch_3`, Validation under `eval_validation/epoch_3`, diagnostics `dynamic_prompt_diagnostics.jsonl`, report `train_report.json`.

### 2026-09-03 - PathVQA unified V20 Layer17 RNG-controlled rerun

- Exact experiment: `pathvqa_qdpt_d768_question_q10_l17_p20_unified_v20_rng_control_seed44`; commit `4467ee6`; PathVQA official Validation, all6,259 questions and832 image clusters, seed/data seed44/42, epoch3-only full evaluation.
- Controlled change: rerun the unified `V20 x 1024` Layer17 static visual Prompt while consuming the same two historical `A_v10` then `S_v8` random draws before initializing Question Projection and Directional CA. The downstream step0 audit exactly matches the retained `[S_v8; A_v10]` seed44 baseline: question-query norm5.464471, text-pooling entropy0.947449, visual-attention entropy0.995510, Cross-Attention delta norm3.705434, slot cosine0.855469 and visual-memory norm6.564379. The unified table remains one20-token parameter group at LR1e-4; the retained baseline uses8 tokens at3e-5 plus10 at1e-4.
- Validation Overall: **58.5237**, standalone image-clustered95% CI **[57.0216,59.8379]**. Yes/No / Free-form: **90.6880 /26.4518**. Per question type: how9.3023, other7.1429, what21.1931, when0.0000, where67.2372, why4.7619, yes/no90.6880; Free-form question-type macro18.2729.
- Trainable parameters: **7,807,232**. Training runtime6,653.36s,1,845 steps and train loss11.50150.
- Versus the uncorrected unified-V20 run: Overall improves **+2.0946**, Yes/No +1.2480 and Free-form +2.9291. Therefore the majority of its original3.1331-point deficit was caused by downstream initialization drift, not V20 length or optimizer collapse.
- Versus the exact retained `[S_v8; A_v10]` seed44 baseline: Overall remains **-1.0385**; V20-only/baseline-only correct counts251/316, exact McNemar `p=0.007141`, image-clustered paired95% CI **[-1.7844,-0.2075]** from1,000 bootstrap iterations. Free-form falls **-1.7230** (152/206, `p=0.005022`), whereas Yes/No changes only-0.3520 (99/110, `p=0.4892`). The residual loss is therefore paired-significant and concentrated in open answers rather than binary calibration.
- Diagnostics: final training-step unified V20 norm0.64958, soft-Prompt norm625.73, text-anchor norm555.64, text delta/anchor0.54868, Workspace norm49.81, Cross-Attention delta/query2.04756, slot cosine0.80859 and visual-attention entropy0.60753. Validation means are slot cosine0.59365, visual-attention entropy0.62815, Cross-Attention delta/query1.16627, text delta/anchor0.52336 and Workspace norm33.16466. The branch is active and finite; after identical initialization, unified V20 still follows a different optimization trajectory from the dual-rate baseline.
- Conclusion/correction: initialization coupling explains about two thirds of the original numerical collapse, so the earlier56.43 score must not be attributed directly to prefix unification. It does **not** explain the full difference: the controlled V20 rerun still has a statistically supported1.04-point Overall and1.72-point Free-form deficit. Per the predeclared stopping rule, retain historical `S8@3e-5 + A_v10@1e-4` as the final architecture, keep V20 only as a negative ablation, and run any remaining layer-sensitivity or cross-dataset experiments with the retained parameterization.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_unified_v20_rng_control_seed44_20260903`; checkpoint `checkpoints/epoch_3`, Validation under `eval_validation/epoch_3`, diagnostics `dynamic_prompt_diagnostics.jsonl`, report `train_report.json`.

### 2026-09-03 - PathVQA layer-sensitivity evaluation loading failure

- Exact experiments: `pathvqa_qdpt_d768_question_q10_l18_p20_s8_av10_seed44` and `pathvqa_qdpt_d768_question_q10_l17_18_19_shared_p20_s8_av10_seed44`; retained `S8@3e-5+A_v10@1e-4` D768 architecture, seed/data seed44/42,3 epochs and epoch3-only Validation protocol.
- Training completed successfully for both experiments. Layer18-only saved a complete epoch3 checkpoint with7,805,184 trainable parameters after1,845 steps, runtime6,526.10s and train loss11.27955. Shared Layer17+18+19 saved a complete epoch3 checkpoint with the same7,805,184 shared parameters after1,845 steps, runtime6,741.31s and train loss11.38814.
- Evaluation failed before inference for both checkpoints. The loader selected the always-present legacy-compatible field `static_visual_prompt_tokens: 0` instead of `private_visual_prompt_tokens: 8` whenever `directional_concat_workspace` existed. It therefore reconstructed `private_prompt_tokens=0` together with `static_visual_write=true` and raised `ValueError: private_prompt_tokens must be positive when static visual write is enabled`.
- Conclusion: this is a checkpoint deserialization regression introduced by unified-V20 support, not a training failure or model result. Both trained checkpoints remain valid and must be evaluated in place after correcting field selection; do not retrain either experiment. No accuracy is available yet.
- Output paths: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l18_p20_s8_av10_seed44_20260903` and `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_18_19_shared_p20_s8_av10_seed44_20260903`.

### 2026-09-04 - PathVQA QDPT-D768 layer sensitivity resolution

- Exact experiments: `pathvqa_qdpt_d768_question_q10_l18_p20_s8_av10_seed44` and `pathvqa_qdpt_d768_question_q10_l17_18_19_shared_p20_s8_av10_seed44`; loader fix commits `835eaeb` and `f23f2c2`. Both reuse their existing epoch3 checkpoints after the evaluation-only failure above. Dataset/data seed remain PathVQA official Validation /42, model seed44, all6,259 questions and832 image clusters, with no Test evaluation.
- Controlled change: the retained D768 `S8@3e-5+A_v10@1e-4` architecture, parameter count7,805,184, optimizer, data order and three-epoch protocol remain fixed. Relative to the Layer17 reference, Layer18-only moves the single shared static-visual/Directional anchor from17 to18. The shared Layer17+18+19 variant applies the same shared parameters at all three layers and uses the final Layer19 workspace for the LLM Prompt; it does not allocate three independent adapters.
- Layer18-only: Overall **58.3959**, standalone image-clustered95% CI **[57.0012,59.7001]**; Yes/No / Free-form **91.3280 /25.5584**. Per question type: how10.8527, other7.1429, what19.6625, when0.0000, where69.4377, why4.7619, yes/no91.3280. Training runtime6,526.10s,1,845 steps and train loss11.27955.
- Layer18-only versus Layer17 reference59.5622: **-1.1663 Overall**, Layer18-only/Layer17-only correct239/312, exact McNemar `p=0.002132`, image-clustered paired95% CI **[-1.9252,-0.4212]** with10,000 iterations. Yes/No changes+0.2880 (103/94, `p=0.5688`), while Free-form falls **-2.6165** (136/218, `p=1.54e-5`); `what` falls-2.6295 (`p=9.68e-5`) and `where`-3.1785 (`p=0.1175`).
- Shared Layer17+18+19: Overall **58.3799**, standalone image-clustered95% CI **[56.8590,59.7839]**; Yes/No / Free-form **91.4560 /25.3989**. Per question type: how6.9767, other14.2857, what20.4867, when0.0000, where64.0587, why4.7619, yes/no91.4560. Training runtime6,741.31s,1,845 steps and train loss11.38814.
- Shared Layer17+18+19 versus Layer17 reference: **-1.1823 Overall**, multi-layer/Layer17-only correct246/320, exact McNemar `p=0.002125`, image-clustered paired95% CI **[-1.9729,-0.3846]**. Yes/No changes+0.4160 (109/96, `p=0.4020`), while Free-form falls **-2.7760** (137/224, `p=5.44e-6`); `what` falls-1.8053 (`p=0.00790`), `where`-8.5575 (`p=1.57e-5`) and `how`-5.4264 (`p=0.01563`).
- Multi-layer versus Layer18-only is a complete Overall tie: **-0.0160**, multi-layer/Layer18-only correct290/291, exact McNemar `p=1.0`, image-clustered paired95% CI **[-0.8214,+0.7999]**. Free-form changes-0.1595 and Yes/No+0.1280, both non-significant. The only clear subgroup difference is `where`-5.3790 for multi-layer (23/45, `p=0.01034`).
- Diagnostics versus the retained Layer17 reference show two distinct non-winning regimes. Layer18 has slot cosine0.6681, visual-attention entropy0.7465, Cross-Attention delta/query0.8842 and text delta/anchor0.4393, weaker than Layer17's0.7118/0.7133/1.1751/0.4987. Multi-layer raises Cross delta/query to1.2015 and text delta/anchor to0.5427 while making visual attention more selective at0.6028, but slot cosine rises to0.7611 and accuracy does not recover. Therefore merely strengthening or repeating the pathway does not guarantee useful evidence; the layer17 representation is better aligned with open/spatial answer generation under this fixed architecture.
- Conclusion: retain **Layer17-only** as the final anchor. Moving toLayer18 significantly harms Overall and Free-form, while shared Layer17+18+19 adds no Overall benefit over Layer18 and sharply worsens spatial `where` accuracy. This establishes an empirical layer-sensitivity result, not a universal claim that layer17 is theoretically unique. Stop the layer search; no Layer16/19/20 or additional layer combinations are justified within the frozen protocol.
- Output paths: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l18_p20_s8_av10_seed44_20260903` and `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_18_19_shared_p20_s8_av10_seed44_20260903`; selected checkpoints `checkpoints/epoch_3`, summaries and predictions under `eval_validation/epoch_3`.

### 2026-09-02 - pathvqa_qdpt_d768_question_q10_l17_p20_no_static_visual_seed44

- Commit/config: commits `20d8ebb` and checkpoint-reload fix `6e1e745`; D768 QDPT seed44 with the entire layer17 static visual insertion removed. The controlled model has no private `S_v8`, no static visual `A_v10`, no visual token insertion/strip and no dynamic visual write. It preserves P20, text anchor A_t10, question-attention-pooled Q10, full pre-Block17 visual K/V, CA768/16, Z10 and `Z -> dynamic LLM Prompt` exactly.
- Dataset and split: PathVQA official Validation, all6,259 questions and832 image clusters; fixed epoch3-only full evaluation. Seed/data seed44/42.
- Controlled change versus D768 seed44 reference: remove all18 Layer17 Static Visual Prompt Tokens (`S_v8+A_v10`) and execute the frozen Block17 once on its unmodified original visual sequence. Directional CA continues to read the same full pre-Block17 visual Token source.
- Trainable parameters: **7,786,752** = soft/text anchors76,800 + Directional/Text modules7,709,952; sparse visual group0. This removes only18,432 parameters from the7,805,184 reference. Training runtime6,142.33s,1,845 steps and train loss11.39386; Prompt LR0.3 and Directional LR1e-4 unchanged.
- Validation Overall: **58.4438**, standalone image-clustered95% CI **[57.0164,59.8655]**. Yes/No / Free-form: **90.9440 /26.0370**. Per question type: how10.8527, other7.1429, what21.7425, when0.0000, where60.1467, why4.7619, yes/no90.9440; Free-form type macro17.4411.
- Paired against the exact D768 seed44 reference59.5622: **-1.1184 Overall**; no-static-only/reference-only correct261/331, exact McNemar `p=0.004530`, image-clustered paired95% CI **[-1.8938,-0.3484]**. Yes/No changes only-0.0960, while Free-form falls **-2.1378**. The largest type loss is `where` **-12.4694**, followed by how-1.5504 and what-0.5495.
- Diagnostics remain active rather than collapsed: slot cosine0.6407, question-pooling entropy0.6430, visual-attention entropy0.6484, Cross-Attention delta/query1.2556, text delta/anchor0.5019 and Z norm33.8075. Static visual write, visual Prompt norms and sparse visual gradients are exactly zero by construction. The text-conditioned route is therefore healthy but cannot recover the missing visual calibration effect.
- Conclusion: reject deletion of the complete static visual insertion. Its gain is statistically significant and concentrated in open/spatial questions, while binary accuracy is unchanged. The former `S_v8` and `A_v10` have no functional distinction after dynamic visual write removal beyond slot position, optimizer group and learning rate; if retained in the paper they should be presented jointly as **18 Layer17 Static Visual Prompt Tokens**, not as two semantic modules. This experiment establishes necessity of the combined static visual Prompt set, not the individual contribution of8 versus10 tokens.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_no_static_visual_seed44_20260902`; checkpoint `checkpoints/epoch_3`, Validation under `eval_validation/epoch_3`, diagnostics `dynamic_prompt_diagnostics.jsonl`, report `train_report.json`. Paired analysis was generated in server-temporary `/tmp/qdpt_no_static_compare_20260902` and can be reproduced from the two saved prediction files.

### 2026-09-02 - PathVQA QDPT-D768 training peak VRAM

- Method/config: locked PathVQA Directional Text-Dynamic-Only D768 training configuration used by the Day 2 multi-seed suite; observation was made during the QDPT-D768 phase.
- GPU: GPU 0, single-GPU training.
- Observed peak device-memory usage: **25,349 MiB (24.75 GiB)**.
- Observation timestamp: **2026-09-02 10:58:46 +08:00**.
- Measurement source: user-provided AutoDL monitoring-panel screenshot. Treat this as an external device-level peak observation, which may include CUDA context and non-PyTorch allocations; it is not interchangeable with `torch.cuda.max_memory_allocated()`.
- Comparison status: pending a Full-Attention LoRA-r8 measurement collected through the same monitoring interface.

### 2026-09-04 - PathVQA Full-Attention LoRA-r8 multi-seed replication (seeds45-46)

- Exact experiments: `pathvqa_lora_full_model_attention_r8_seed45_20260904` and `pathvqa_lora_full_model_attention_r8_seed46_20260904`; commit `f3dc3c3`. Both use Full-Attention LoRA-r8 with alpha16, dropout0.05 and LR1e-4 on all24 visual Attention `qkv/proj` modules and all36 LLM Self-Attention `q/k/v/o` modules. Dataset/data seed remain PathVQA train19,654 /42; each run trains3 epochs with micro-batch1 and gradient accumulation32, then evaluates only epoch3 on the complete Validation split of6,259 questions and832 image clusters. Test was not run.
- Seed45: Overall **59.2427**, standalone image-clustered95% CI **[57.7052,60.6885]**; Yes/No / Free-form **91.4560 /27.1219**. Per question type: how11.6279, other14.2857, what21.1538, when7.6923, where71.3936, why4.7619 and yes/no91.4560; Free-form question-type macro21.8192. Training status passed with1,845 steps, runtime14,766.43s and train loss0.585167. Evaluation TTFT mean0.057278s, weighted TPOT0.029367s/token and34.052 decode tokens/s.
- Seed46: Overall **59.2107**, standalone image-clustered95% CI **[57.6666,60.6539]**; Yes/No / Free-form **91.5200 /26.9943**. Per question type: how12.4031, other21.4286, what20.6044, when7.6923, where73.3496, why4.7619 and yes/no91.5200; Free-form question-type macro23.3733. Training status passed with1,845 steps, runtime14,931.07s and train loss0.585241. Evaluation TTFT mean0.057887s, weighted TPOT0.030856s/token and32.408 decode tokens/s.
- Parameter and target audit: both runs report exactly **7,077,888** trainable parameters, matching the prediction, and select all expected48 visual plus144 language Attention Linear modules. Both output directories contain the final adapter, training report, epoch3 Validation summary, comparisons and predictions; neither run has a partial-evaluation or completion failure.
- Three-seed LoRA summary (44/45/46): Overall **59.2640 +/- 0.0666** sample standard deviation; Yes/No **91.7227 +/- 0.4077**; Free-form **26.8986 +/- 0.2836**. The corresponding locked QDPT-D768 means are59.0030+/-0.4859,91.2107+/-0.9713 and26.8879+/-1.4185, so QDPT minus LoRA is **-0.2610 Overall, -0.5120 Yes/No and -0.0107 Free-form** on the three-seed means. Matched Overall differences for seeds44/45/46 are+0.2236/-0.5592/-0.4473; the direction is not consistently favorable to QDPT.
- Efficiency comparison: QDPT-D768 uses7,805,184 parameters, **10.27% more** than LoRA-r8, but its seed45/46 training runtimes6,473.07/6,439.31s are about2.29x faster than LoRA's14,766.43/14,931.07s under these recorded runs. Device-level LoRA peak VRAM remains unrecorded and must not be inferred from runtime or parameter count.
- Conclusion: the defensible PathVQA claim is performance parity, not superiority. LoRA has a0.261-point mean Overall advantage and much lower seed variance; QDPT has essentially identical mean Free-form performance, a transparent question-to-visual-evidence path and substantially shorter observed training time. QDPT's seed44 Free-form advantage does not reproduce as a stable mean advantage, so the paper must not present that single-seed decomposition as the general result. Formal pooled or per-seed paired significance analysis remains separate from this descriptive three-seed summary.
- Output paths: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r8_seed45_20260904` and `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r8_seed46_20260904`; selected checkpoints `checkpoints/epoch_3`, summaries and predictions under `eval_validation/epoch_3`, reports `train_report.json`.

### 2026-09-04 - PathVQA QDPT-D768 learned-static-query control seed44

- Exact experiment: `pathvqa_qdpt_d768_learned_q10_l17_p20_s8_av10_seed44_20260904`; PathVQA official train19,654 and complete Validation6,259 with832 image clusters, seed/data seed44/42,3 epochs and epoch3-only full evaluation. Test was not run.
- Controlled change: replace the final QDPT-D768 question-attention-pooled `Q10` with ten directly learned static Query tokens. The retained `S8@3e-5+A_v10@1e-4` Layer17 static visual Prompt, full Layer17 visual K/V, D768/16-head Directional Cross-Attention, Z10, P20/A_t10 text Prompt interface, optimizer, training schedule and **7,805,184** trainable-parameter count remain fixed.
- Validation Overall: **57.1817**, standalone image-clustered95% CI **[55.7038,58.6157]**; Yes/No / Free-form **89.6000 /24.8564**. Per question type: how10.8527, other7.1429, what20.2904, when0.0000, where60.3912, why0.0000 and yes/no89.6000; Free-form question-type macro16.4462.
- Paired against the exact question-guided D768 seed44 reference59.5622: **-2.3806 Overall**, static-only/question-guided-only correct205/354, exact McNemar `p=3.05e-10`, image-clustered paired95% CI **[-3.1377,-1.6077]** with10,000 bootstrap iterations. Yes/No falls1.4400 and Free-form3.3184; the largest question-type losses are `where` -12.2249, `why` -4.7619, `what` -2.0016 and `how` -1.5504.
- Training and diagnostics:1,845 steps, runtime6,324.05s and train loss11.42890. The static-query path is active rather than dead: final shared Workspace gradient norm is0.99975 and Cross-Attention delta/query reaches4.1466. However, slot pairwise cosine rises to0.9336 near training end; full-validation means remain0.6713 slot cosine,0.7596 visual-attention entropy,2.1994 Cross delta/query and0.3013 text delta/anchor. This indicates that unconditioned learned queries can strongly read the image but tend toward generic, redundant visual summaries.
- Conclusion: the current-question-conditioned Query is a necessary part of QDPT, not a replaceable parameter-matched learned-query/Q-Former-style aggregator. The statistically significant loss is especially concentrated in open and spatial answers, matching the intended role of question-guided evidence selection. This is a completed mechanism ablation; do not spend additional seeds on the learned-static-query control.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_learned_q10_l17_p20_s8_av10_seed44_20260904`; selected checkpoint `checkpoints/epoch_3`, Validation summary and predictions under `eval_validation/epoch_3`, diagnostics `dynamic_prompt_diagnostics.jsonl`, report `train_report.json`.

### 2026-09-04 - SLAKE final QDPT-D768 multi-seed evaluation (seeds44-46)

- Exact experiments: `slake_qdpt_d768_question_q10_l17_p20_s8_av10_seed44_20260904`, `slake_qdpt_d768_question_q10_l17_p20_s8_av10_seed45_20260904` and `slake_qdpt_d768_question_q10_l17_p20_s8_av10_seed46_20260904`; final frozen QDPT-D768 configuration at commit `b6736f1`. Each run uses `S8@3e-5+A_v10@1e-4`, question-attention-pooled Q10, full Layer17 visual K/V, D768/16-head Directional Cross-Attention, Z10 written only to the LLM Prompt, P20/A_t10 and no dynamic visual-Z write. Each has exactly **7,805,184** trainable parameters.
- Dataset and protocol: SLAKE train split for3 epochs, seed/data seeds44-46/42; only epoch3 is evaluated on the complete official Test split of2,094 questions. All three summaries report zero missing and zero extra predictions. This is direct architecture and optimizer transfer from PathVQA; no SLAKE-specific width, layer, Prompt-length or learning-rate tuning was performed.
- Seed44: Overall **77.65**; CLOSED / OPEN **84.45 /73.13**; KVQA / VQA **64.04 /79.64**; EN / ZH **77.95 /77.35**. Training runtime4,610.30s, train loss3.29032. Evaluation TTFT mean0.064015s, weighted TPOT0.015924s/token and62.800 decode tokens/s.
- Seed45: Overall **76.70**; CLOSED / OPEN **83.01 /72.50**; KVQA / VQA **59.18 /79.26**; EN / ZH **77.47 /75.90**. Training runtime4,605.77s, train loss3.43672. Evaluation TTFT mean0.063552s, weighted TPOT0.015548s/token and64.316 decode tokens/s.
- Seed46: Overall **76.74**; CLOSED / OPEN **83.13 /72.50**; KVQA / VQA **60.67 /79.09**; EN / ZH **77.47 /75.99**. Training runtime4,617.10s, train loss3.58733. Evaluation TTFT mean0.064380s, weighted TPOT0.016588s/token and60.286 decode tokens/s.
- Three-seed summary: Overall **77.03 +/- 0.54** sample standard deviation; CLOSED **83.53 +/- 0.80**; OPEN **72.71 +/- 0.36**; KVQA **61.30 +/- 2.49**; VQA **79.33 +/- 0.28**; EN **77.63 +/- 0.28**; ZH **76.41 +/- 0.81**. Mean training runtime is4,611.06s.
- Diagnostics: all three runs retain active question-conditioned visual reading. Full-Test visual-attention entropy is0.9112/0.8603/0.9448 and Cross-Attention delta/query is2.2561/1.7190/1.8844 for seeds44/45/46. Slot cosine is high at0.9540/0.8844/0.8967, but the complete path remains finite and produces stable Overall and OPEN scores. The largest seed variation is concentrated in KVQA rather than VQA or OPEN.
- Conclusion: the frozen QDPT-D768 method transfers to SLAKE at approximately77.0 Overall with moderate Overall variance and stable OPEN/VQA behavior. Seed44 exceeds the historical Static Prompt seed44 result74.40 by3.25 points while using more parameters; relative claims against Full-Attention LoRA must wait for the matched SLAKE LoRA run. The prior high-capacity Full Workspace seed44 remains0.72 points higher at78.37 but uses76.90M parameters, so D768 preserves most of that accuracy with roughly one tenth the trainable parameters.
- Output paths: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_qdpt_d768_question_q10_l17_p20_s8_av10_seed44_20260904`, `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_qdpt_d768_question_q10_l17_p20_s8_av10_seed45_20260904` and `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_qdpt_d768_question_q10_l17_p20_s8_av10_seed46_20260904`; selected checkpoints `checkpoints/epoch_3`, summaries and predictions under `eval_test/epoch_3`, reports `train_report.json`.
- Operational correction (2026-09-05): `slake_qdpt_d768_question_q10_l17_p20_s8_av10_seed44_20260905` was an accidental exact duplicate started after the completed directories were overlooked. The user manually interrupted it within minutes; it has no completed checkpoint or evaluation and is not a valid result. Do not resume or include it in any table.

### 2026-09-05 - SLAKE Full-Attention LoRA-r8 multi-seed evaluation (seeds44-46)

- Exact experiments: `slake_lora_full_model_attention_r8_seed44_20260905`, `slake_lora_full_model_attention_r8_seed45_20260905` and `slake_lora_full_model_attention_r8_seed46_20260905`; commit `7b1c16a`. All runs apply rank8, alpha16, dropout0.05 LoRA with LR1e-4 to all24 visual Attention `qkv/proj` modules and all36 LLM Self-Attention `q/k/v/o` modules. The audit selects exactly48 visual plus144 language Linear targets and reports exactly **7,077,888** trainable parameters.
- Dataset and protocol: SLAKE train split9,834 samples,3 epochs, seed/data seeds44-46/42, micro-batch1 and gradient accumulation32. Only the epoch3 adapter is evaluated on all2,094 official Test questions with `answer_mode=raw`; every run reports zero missing and zero extra predictions.
- Seed44: Overall **81.95**; CLOSED / OPEN **86.84 /78.70**; KVQA / VQA **71.91 /83.42**; EN / ZH **83.13 /80.74**. Training runtime7,028.57s and train loss0.217572. TTFT mean0.071506s, weighted TPOT0.023910s/token and41.824 decode tokens/s.
- Seed45: Overall **81.57**; CLOSED / OPEN **87.44 /77.66**; KVQA / VQA **68.54 /83.47**; EN / ZH **82.38 /80.74**. Training runtime7,068.04s and train loss0.217225. TTFT mean0.071921s, weighted TPOT0.024151s/token and41.405 decode tokens/s.
- Seed46: Overall **81.95**; CLOSED / OPEN **86.72 /78.78**; KVQA / VQA **70.79 /83.58**; EN / ZH **83.03 /80.83**. Training runtime7,020.87s and train loss0.217709. TTFT mean0.072089s, weighted TPOT0.024591s/token and40.665 decode tokens/s.
- Three-seed summary: Overall **81.82 +/- 0.22** sample standard deviation; CLOSED **87.00 +/- 0.39**; OPEN **78.38 +/- 0.62**; KVQA **70.41 +/- 1.72**; VQA **83.49 +/- 0.08**; EN **82.85 +/- 0.41**; ZH **80.77 +/- 0.05**. Mean training runtime is7,039.16s.
- Matched comparison against QDPT-D768: QDPT minus LoRA Overall is **-4.30/-4.87/-5.21** for seeds44/45/46, and the three-seed mean gap is **-4.79**. QDPT-only/LoRA-only correct counts are56/146,53/155 and53/162, with exact McNemar `p=1.91e-10`, `8.62e-13` and `4.94e-14`. The gap is therefore large, directionally identical and paired-significant in every seed, not seed variance or an evaluation-set mismatch.
- Breakdown comparison of three-seed means, QDPT minus LoRA: CLOSED **-3.47**, OPEN **-5.67**, KVQA **-9.11**, VQA **-4.16**, EN **-5.22** and ZH **-4.36**. The largest deficit is KVQA and the deficit is larger on OPEN than CLOSED, indicating that QDPT's frozen-LLM Prompt interface is especially limited for domain knowledge/answer mapping and open generation; this is not merely binary-answer calibration.
- Efficiency tradeoff: QDPT-D768 uses7,805,184 parameters,10.27% more than LoRA-r8, but its mean training runtime4,611.06s is1.53x faster than LoRA. QDPT mean TTFT is0.063982s and mean weighted TPOT0.016020s/token, versus LoRA0.071839s and0.024217s/token; the Prompt method leaves frozen-LLM decoding substantially lighter despite lower task accuracy. Runtime observations are implementation-specific and must not be presented as hardware-independent complexity results.
- Conclusion: unlike PathVQA, SLAKE decisively rejects performance parity between final QDPT-D768 and Full-Attention LoRA-r8. Even the76.90M-parameter Full Workspace seed44 result78.37 remains3.58 points below matched LoRA seed44, so simply restoring capacity is not a credible fix. The defensible cross-dataset story is a clear accuracy-efficiency tradeoff and a mechanism-focused Prompt method, not universal LoRA replacement or parameter-performance superiority.
- Publication placement decision (2026-09-06): preserve this complete result as a different-adaptation-family reference in the appendix rather than repeatedly centering the main paper on LoRA. The controlled main table will instead compare frozen-backbone Prompt methods under the same protocol. The main text must still acknowledge once that the appendix reference is stronger on SLAKE; appendix placement changes narrative scope, not the factual conclusion or reporting obligation.
- Output paths: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/lora/slake_lora_full_model_attention_r8_seed44_20260905`, `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/lora/slake_lora_full_model_attention_r8_seed45_20260905` and `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/lora/slake_lora_full_model_attention_r8_seed46_20260905`; selected adapters `checkpoints/epoch_3`, summaries and predictions under `eval_test/epoch_3`, reports `train_report.json`.

### 2026-09-07 - PathVQA QDPT-D768 question-only / w/o visual CA seed44

- Exact experiment: `pathvqa_qdpt_d768_question_only_q10_l17_p20_s8_av10_seed44`; PathVQA official train19,654 and complete Validation6,259 with832 image clusters, seed/data seed44/42,3 epochs and epoch3-only full evaluation. Test was not run.
- Controlled change: preserve the retained `S8@3e-5+A_v10@1e-4` Layer17 static visual Prompt, question-attention-pooled Q10, P20/A_t10 text Prompt interface, D768 output transformation, optimizer, data order and initialization, but replace `Z=Q+CA(Q,V,V)` with `Z=Q`. The original image and question still enter the frozen Qwen3-VL normally; only the auxiliary Directional visual K/V read is disabled. The Cross-Attention parameters remain instantiated for bit-identical initialization and checkpoint structure but are dormant and receive no gradient.
- Parameter and training audit: nominal checkpoint trainable structure remains **7,805,184** parameters, including the dormant visual-CA tensors; do not interpret that number as the active parameter requirement of the question-only path. Training completed1,845 steps in6,450.67s with train loss11.48642. Evaluation audit reports `visual_conditioning=question_only`, zero visual tokens/projection/Cross-Attention delta and no visual dynamic write.
- Validation Overall: **57.6290**, standalone image-clustered95% CI **[56.1769,58.9892]**. Yes/No / Free-form: **89.7280 /25.6222**. Per question type: how10.0775, other14.2857, what20.8006, when0.0000, where62.8362, why4.7619 and yes/no89.7280; Free-form question-type macro18.7936.
- Paired against the exact full QDPT-D768 seed44 reference59.5622: **-1.9332 Overall**; question-only/full-QDPT exclusive correct counts237/358, exact McNemar `p=7.98e-7`, image-clustered paired95% CI **[-2.7582,-1.1009]** with10,000 bootstrap iterations. Yes/No falls **-1.3120** (87/128, `p=0.00624`) and Free-form falls **-2.5526** (150/230, `p=4.77e-5`). The largest type loss is `where` **-9.7800** (18/58, `p=4.71e-6`), followed by how-2.3256 and what-1.4914.
- Diagnostics: the remaining question-conditioned text route is active and finite rather than collapsed. Full-Validation means are question/workspace norm25.8395, text delta/anchor0.5402, text-pooling entropy0.6280 and slot pairwise cosine0.6132; all visual-conditioning and Cross-Attention diagnostics are exactly zero by construction. TTFT mean is0.050834s, weighted TPOT0.019472s/token and decode speed51.356 tokens/s.
- Conclusion: question-conditioned Prompt generation alone is useful but insufficient. Correct visual K/V reading contributes a paired-significant1.93-point gain affecting both binary and open answers, with the strongest effect on spatial questions. Together with the previous visual-K/V mismatch loss of7.03 points, the mechanism evidence is now complete: removing visual evidence hurts, replacing it with incorrect evidence hurts much more, and correctly aligned question-to-visual Cross-Attention performs best. Retain the visual-CA path and mark the question-only control complete; no additional seed is justified for this mechanism ablation.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_only_q10_l17_p20_s8_av10_seed44_20260907`; selected checkpoint `checkpoints/epoch_3`, Validation summary and predictions under `eval_validation/epoch_3`, diagnostics `dynamic_prompt_diagnostics.jsonl`, report `train_report.json`.

### 2026-09-07 - Electrical QDPT-D768 startup failure

- Exact experiment: `electrical_qdpt_d768_question_q10_l17_p20_s8_av10_seed44`; requested through `RUN_TARGET=electrical_qdpt_d768_seed44` on the private electrical dataset, seed44. No training step or evaluation was reached, so no score, checkpoint or parameter-performance conclusion exists.
- Intended controlled configuration: final QDPT-D768 with question-attention-pooled Q10, Layer17 visual K/V, retained `S8+A_v10` static visual Prompt, P20/A_t10 and no dynamic visual write. The launcher CPU suite passed44 tests before model loading.
- Failure: dataset construction passed `TRAIN_EXPERT_JSONS`, intentionally defined as a tuple of eight JSON paths, into `FourViewMMRLDataset`. Both `normalize_json_paths()` and the subsequent `load_jsons()` recognized only `list` as a multi-file collection. `normalize_json_paths()` therefore called `os.fspath()` on the tuple and raised `TypeError: expected str, bytes or os.PathLike object, not tuple` before the first batch.
- Resolution: treat both list and tuple inputs as multi-file path collections in `normalize_json_paths()` and `load_jsons()`, with a regression test that loads two tuple-provided JSON sources and preserves per-item source paths. This is an input-container compatibility bug, not a failed model hypothesis. Rerun the same target after pulling the fix; do not change experiment naming or hyperparameters.
- Correction after the second startup attempt: the first fix exposed the analogous image-root bug one stage later. `TRAIN_EXPERT_IMAGE_DIRS` is a tuple of four roots, while `build_image_mapping()` also recognized only lists; it returned the tuple as a supposed single root and `_resolve_img()` failed at `os.path.join(tuple, image_file)` before dataset sampling. No training step, checkpoint or score was produced. The complete resolution extends tuple support to `build_image_mapping()` and adds a two-root mapping regression test. Before another GPU launch, the real eight-JSON/four-root configuration must pass a server-side no-model path-resolution preflight.
### 2026-09-08 - pathvqa_grasp_reimpl_n4_h512_seed44_20260907

- Commit/config: initial independent GRASP approximation at `02a7aca`; `N=4`, bottleneck `h=512`, Entmax-1.5, four trainable region Prompt prototypes, frozen Qwen3-VL, AdamW LR1e-4, weight decay0.01,10% warmup and linear decay.
- Dataset and split: PathVQA train19,654; complete official Validation6,259 questions with832 image clusters. Only epoch3 was evaluated; Test was not run.
- Seed / data seed:44 /42.
- Controlled method: post-`visual.merger` tokens are pooled into four fixed spatial blocks; a frozen-LLM context representation and projected block features route four Prompt prototypes into one global Prompt token. Trainable parameters are exactly **2,632,704** =10,240 Prompt-prototype parameters +2,622,464 projection parameters.
- Validation Overall: **45.0871**; image-clustered95% CI **[43.8178,46.2854]**.
- Yes/No / Free-form: **82.9120 /7.3708**. Per question type: how1.5504, other0.0000, what6.0440, when0.0000, where18.3374, why0.0000 and yes/no82.9120; Free-form question-type macro4.3220.
- Training:3 epochs and1,845 steps; runtime6,660.85s, reported train loss23.5023. Logged epoch-window loss means fall from38.447 in epoch1 to16.826 in epoch2 and15.784 in epoch3; the final logged loss is15.36. Raw global gradient norms remain extremely large (epoch means331.1/222.6/249.0) and are clipped to1.0.
- Diagnostics: all93 records are finite. Across all records, Entmax zero-weight fraction averages0.00134, normalized routing entropy0.9645 and maximum region weight0.3348. Over the last30 records the zero fraction is exactly0, entropy0.9798 and maximum weight0.3190, so the intended sparse region selection converges toward near-uniform four-block averaging. Prompt-prototype norm changes only from approximately2.03 to2.08; final-window global Prompt norm is0.5822. Prototype and projection gradients remain active at0.9852 and0.1636, respectively, ruling out a detached branch.
- Implementation audit after completion: this run is **not accepted as a faithful GRASP baseline**. The global Prompt was reserved at the absolute start of the full chat sequence instead of being concatenated immediately with the visual-token segment as required by Eq.6-7. The frozen-LLM query encoded all pre-answer nonvisual chat/template tokens rather than the raw question tokens specified by Eq.2. The unified3-epoch protocol also differs materially from the paper's up-to20 epochs with patience5; at LR1e-4 the loss is still descending and the Prompt barely moves. These implementation/protocol deviations precede any claim that GRASP itself is unsuitable for medical VQA.
- Conclusion: the45.09 result is a valid negative record for the initial approximation but must not enter the direct-comparison main table. Correct the Prompt placement and exact question-only encoding first; then decide explicitly whether to retain the common3-epoch budget or grant the reproduced baseline its published convergence protocol. Do not launch SLAKE from the flawed checkpoint path. The shell history contains `RUN_TARGET=slake_grasp_seed44`, but no SLAKE GRASP output directory, process, summary or log exists on the current container, so no SLAKE experiment is recorded as completed.
- Output/log path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/grasp/pathvqa_grasp_reimpl_n4_h512_seed44_20260907`; checkpoint `checkpoints/epoch_3`; Validation summary/predictions under `eval_validation/epoch_3`; diagnostics `grasp_diagnostics.jsonl`; training report `train_report.json`.
### 2026-09-08 - PathVQA QDPT-D768 10-epoch convergence marathon seed44

- Exact experiment: `pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_marathon10_seed44`; commit `feb4fb9`. Final QDPT-D768 architecture with P20, text anchor A_t10, question-guided Q10, full code-index17 visual K/V, D768/16-head Cross-Attention, static visual `S8@3e-5+A_v10@1e-4`, no dynamic visual write and exactly **7,805,184** trainable parameters.
- Dataset/protocol: PathVQA official train19,654, model/data seeds44/42, effective batch32 and10 epochs. The linear scheduler horizon is10 epochs, so its epoch3 is not a bitwise reproduction of the former3-epoch scheduler endpoint. Complete Validation6,259 questions /832 image clusters was evaluated after every epoch3-10; Test was not run.
- Epoch3-10 Overall: **56.4467 /57.2456 /58.6675 /58.7794 /57.4852 /57.1817 /57.3894 /57.1657**. Corresponding Yes/No:89.9840/89.6000/90.5920/91.2320/90.3680/90.7520/90.4000/90.7200; Free-form:23.0057/24.9840/26.8347/26.4199/24.6969/23.7077/24.4735/23.7077.
- Best marathon checkpoint: **epoch6**, Overall **58.7794**, Yes/No **91.2320**, Free-form **26.4199**, standalone image-clustered95% CI **[57.2920,60.2058]**. Per question type: how11.6279, other14.2857, what20.8791, when7.6923, where67.2372, why14.2857 and yes/no91.2320; Free-form type macro22.6680.
- Comparison with the retained3-epoch seed44 result59.5622: marathon best is **-0.7828 Overall**, +0.1920 Yes/No and -1.7550 Free-form. Epoch10 is **-2.3965 Overall** below the retained result. Because scheduler horizons differ, this is a protocol comparison rather than a paired checkpoint continuation experiment.
- Optimization/runtime:6,150 optimizer steps, total reported runtime27,712.15s (7.70h, including in-process Validation callbacks) and average train loss8.79945. Latest logged loss across epoch3-10 is9.6446/9.0091/8.6603/8.0499/8.7339/7.1639/5.8936/5.3965. Validation peaks at epoch6 while training fit continues improving, providing direct evidence that later optimization does not improve generalization under this schedule. The eight full evaluations consumed approximately94.95 minutes in total.
- Best-checkpoint timing: TTFT mean0.052259s, weighted TPOT0.019584s/token and51.062 decode tokens/s. All6259 requests completed successfully.
- Conclusion: the10-epoch budget does not rescue or improve QDPT. Retain the original3-epoch linear schedule and its multi-seed results; do not launch additional QDPT long-training or learning-rate-search runs during paper completion. The negative result informs convergence reporting but does not replace the main checkpoint.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_marathon10_seed44_20260908`; checkpoints`epoch_3` through`epoch_10`, per-epoch summaries under`eval_validation/epoch_N`, compact record`marathon_progress.tsv`, report`train_report.json`. Figure: `figures/qdpt_d768_marathon_curve.svg` and PNG counterpart.

### 2026-09-09 - PathVQA corrected-query GRASP with reversed Prompt order

- Exact experiment: `pathvqa_grasp_reimpl_corrected_n4_h512_seed44_20260909`; commits `56e84ed` and `6a4bdd7`. PathVQA train19,654, complete Validation6,259 /832 image clusters, seed/data seed44/42,3 epochs and epoch3-only evaluation. The run completed training and evaluation with the intended2,632,704 trainable parameters.
- Controlled changes relative to the initial45.0871 approximation: encode separately tokenized raw-question tokens with the frozen LLM instead of pooling the pre-answer chat context, and move the single global Prompt from the absolute chat start to the position immediately after the visual segment. N=4, h=512, Entmax-1.5, optimizer and training protocol remained fixed.
- Validation Overall: **40.7254**; image-clustered95% CI **[39.37,41.97]**. Yes/No / Free-form: **74.91 /6.64**. Relative to the initial approximation, Overall changes **-4.3617**, Yes/No approximately-8.00 and Free-form approximately-0.73. Relative to Frozen Base34.77 it remains about+5.96 Overall, but it is far below the PathVQA Static Prompt epoch3 Validation54.87.
- Evaluation timing visible in the completed summary: TTFT mean0.066767s and TPOT0.019155s/token (52.206tokens/s). All6,259 predictions completed.
- Post-run paper audit found a decisive implementation error: GRASP Eq.(6) defines `T'=[p_global,T]`, and Eq.(7) defines `[T',X_Q]=[p_global,T,X_Q]`. This run instead implemented `[T,p_global,X_Q]`. In a causal decoder the visual tokens cannot attend to a Prompt placed after them, so this is not a faithful test of the published ordering.
- Conclusion: preserve40.7254 as a completed negative engineering record, but exclude it from every GRASP comparison table and do not interpret it as architecture failure. The raw-question correction is faithful; the Prompt order is reversed. The only justified rerun is a position-only correction that inserts the Prompt immediately before Qwen's visual segment while preserving the raw-question path and all hyperparameters.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/grasp/pathvqa_grasp_reimpl_corrected_n4_h512_seed44_20260909`; checkpoint`checkpoints/epoch_3`, summary/predictions under`eval_validation/epoch_3`, diagnostics`grasp_diagnostics.jsonl`, report`train_report.json`.

### 2026-09-09 - PathVQA paper-order GRASP reimplementation seed44

- Exact experiment: `pathvqa_grasp_reimpl_paper_order_n4_h512_seed44`; commit `6342f0d`. PathVQA train19,654 and complete Validation6,259 /832 image clusters, seed/data seed44/42,3 epochs and epoch3-only evaluation. The checkpoint contains exactly **2,632,704** trainable parameters:10,240 Prompt-prototype and2,622,464 projection parameters.
- Controlled change: relative to the preceding40.7254 engineering run, move the single generated global Prompt from after the visual segment to immediately before Qwen's `<|vision_start|>`, yielding the paper-specified causal order `[Prompt, Visual, Question]`. The separately tokenized raw-question frozen-LLM encoding, post-merger4-block visual grid, `N=4`, `h=512`, Entmax-1.5, optimizer and all data/training settings remain fixed.
- Validation Overall: **39.7508**; image-clustered95% CI **[38.5286,40.9129]**. Yes/No / Free-form: **75.3600 /4.2438**. Per question type: how1.5504, other0.0000, what2.7865, when0.0000, where14.6699, why0.0000 and yes/no75.3600; Free-form question-type macro3.1678.
- Relative to the incorrect post-visual Prompt run, paper-order placement changes Overall by **-0.9746**, Yes/No by+0.45 and Free-form by-2.3962. Relative to Frozen Base34.77 it is approximately+4.98 Overall, but remains far below Static Prompt and QDPT under the same PathVQA evaluation family.
- Diagnostics rule out a dead router. Late Entmax zero-weight fraction varies0.125-0.500, normalized entropy0.35-0.52 and maximum region weight0.58-0.80; Prompt prototypes receive gradient norm about0.99 and projection gradients remain nonzero. The generated global Prompt norm remains only0.76-0.88 while question and visual-block norms are roughly130-161 and40-44. The branch learns sparse spatial selection, but its single prototype-mixture Token does not carry enough transferable answer evidence for PathVQA, especially Free-form generation.
- Evaluation timing: TTFT mean0.062563s, weighted TPOT0.015733s/token,63.56 decode tokens/s and37.201 end-to-end generated tokens/s; all6,259 requests completed.
- Conclusion: this is the first formally usable GRASP reimplementation result after correcting both question input and causal Prompt order. It establishes that GRASP transfers poorly under the locked3-epoch Qwen3-VL/PathVQA protocol; it does not establish that the original20-epoch remote-sensing method is universally ineffective. Stop GRASP hyperparameter and SLAKE runs in the current project. If reported, label it clearly as an independent reimplementation under the unified protocol rather than an official score.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/grasp/pathvqa_grasp_reimpl_paper_order_n4_h512_seed44_20260909`; checkpoint`checkpoints/epoch_3`, summary/predictions under`eval_validation/epoch_3`, diagnostics`grasp_diagnostics.jsonl`, report`train_report.json`.

### 2026-09-09 - PathVQA CoCoOp-style P20/H160 seed44

- Exact experiment: `pathvqa_cocoop_style_p20_h160_seed44_20260909`; PathVQA train/complete official Validation, seed/data seed44/42,3 epochs and epoch3-only full evaluation. Test was not run.
- Controlled method: frozen post-merger LLM-space visual Tokens are mean pooled and passed through a normally initialized `2560->160->2560` Meta-Net. Its single image-conditioned bias is added to all20 embedding-row-initialized static Prompt Tokens before the complete chat. The method has no question-Token access, Layer17 Prompt, visual-encoder write or QDPT Directional CA. Prompt/Meta-Net learning rates are0.3/3e-4.
- Trainable parameters: **873,120** exactly =51,200 static P20 parameters +821,920 Meta-Net parameters.
- Validation Overall: **57.4053** (3,593/6,259; displayed57.41); image-clustered95% CI **[55.9473,58.7765]** across832 image clusters. Yes/No / Free-form: **89.8560 /25.0479**. Per question type: how9.3023, other14.2857, what20.9576, when0.0000, where57.7017, why4.7619 and yes/no89.8560; Free-form question-type macro17.8349.
- Relative point estimates: versus PathVQA Static Prompt epoch3 Validation54.87, CoCoOp-style gains approximately+2.54 Overall while using an image-conditioned Meta-Net. Versus matched-seed QDPT-D76859.5622 it is-2.1569, and versus the Sandwich placement60.7765 it is-3.3712. The largest mechanism-relevant deficit is `where`:57.7017 versus72.6161 for QDPT and76.0391 for Sandwich, supporting question-guided visual evidence selection beyond global image conditioning. Paired significance is not yet computed.
- Training completed3 epochs in5,962.33s with train loss11.74265. The Meta-Net is active rather than suppressed: over the final eight diagnostic windows its gradient norm remains0.9989-0.9992, while soft-Prompt gradient norm is0.0407-0.0463. Image-feature norm is20.97-24.84, generated bias norm43.28-54.85 and bias/static Prompt norm ratio0.180-0.229. The result therefore reflects an optimized image-conditioned branch, not detachment or collapse.
- Evaluation timing: TTFT mean0.048588s, weighted TPOT0.019554s/token,51.14 decode tokens/s and request mean0.099745s.
- Conclusion: the CoCoOp-style baseline is useful and parameter-efficient rather than collapsed: image-only conditional Prompting materially improves the static baseline with only0.873M trainable parameters. It remains clearly below question-guided QDPT, especially on spatial questions, so global image conditioning does not replace current-question Q to visual K/V retrieval. Do not enlarge H160 merely to chase QDPT until diagnostics are recovered; retain this as the faithful lightweight primary CoCoOp-style result and treat any future capacity-matched variant as a separate control.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/cocoop/pathvqa_cocoop_style_p20_h160_seed44_20260909`; checkpoint`checkpoints/epoch_3`, summary/predictions under`eval_validation/epoch_3`, expected diagnostics`cocoop_diagnostics.jsonl`, report`train_report.json`.

### 2026-09-10 - PathVQA QDPT causal Prompt placement controls seed44

- Exact experiments: `pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_all_after_visual_seed44_20260910` and `pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_reversed_sandwich_seed44_20260910`; implementation commit `74e87a9`. Both use PathVQA train19,654 and complete official Validation6,259 /832 image clusters, seed/data seed44/42,3 epochs and epoch3-only evaluation. Each retains the final D768 QDPT parameters, initialization, optimizer and exactly **7,805,184** trainable parameters; only the causal order of the static `P20`, visual tokens and dynamic `Z10` changes.
- All-after-visual order `[Visual; P20; Z10; Question]`: Overall **59.2587**, image-clustered95% CI **[57.8173,60.7160]**; Yes/No / Free-form **91.6160 /26.9943**. Per question type: how12.4031, other14.2857, what21.3501, when0.0000, where69.1932, why4.7619 and yes/no91.6160. Training runtime6,447.48s and train loss11.51436.
- Reversed-sandwich order `[Z10; Visual; P20; Question]`: Overall **58.1243**, image-clustered95% CI **[56.6195,59.4721]**; Yes/No / Free-form **91.4880 /24.8564**. Per question type: how9.3023, other14.2857, what19.7802, when0.0000, where63.5697, why4.7619 and yes/no91.4880. Training runtime6,463.69s and train loss11.58449.
- Reference sandwich `[P20; Visual; Z10; Question]` is **60.7765/92.7360/28.9100**. Therefore all-after loses **1.5178 Overall** and reversed sandwich loses **2.6522 Overall**. The result is not a generic benefit from placing Prompt tokens near the question: static `P20` works best before vision, where causal visual tokens can read the domain/task prior, while question-conditioned evidence `Z10` works best after vision and immediately before the question. Reversing these functional positions is the strongest failure and mainly damages Free-form and spatial `where` accuracy.
- Output paths: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_all_after_visual_seed44_20260910` and `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_reversed_sandwich_seed44_20260910`; checkpoints`checkpoints/epoch_3`, summaries/predictions under`eval_validation/epoch_3`, reports`train_report.json`.

### 2026-09-10 - PathVQA Static Visual Prompt Layer17 V20 seed44

- Exact experiment: `pathvqa_static_visual_prompt_l17_v20_seed44_20260910`; implementation commit `6bb24d8`. PathVQA train19,654 and complete official Validation6,259 /832 image clusters, seed/data seed44/42,3 epochs and epoch3-only evaluation.
- Controlled method: train only20 static visual Prompt tokens (`V20 x 1024`) at LR1e-4, inserted before frozen visual Block17 and stripped immediately after the single Block execution. There is no LLM-side Prompt, question-conditioned retrieval, dynamic Prompt or other trainable branch. Trainable parameters are exactly **20,480**.
- Validation Overall: **35.9482**, image-clustered95% CI **[34.7755,37.0823]**; Yes/No / Free-form **68.7040 /3.2865**. Per question type: how2.3256, other0.0000, what3.1005, when0.0000, where5.1345, why0.0000 and yes/no68.7040.
- Training runtime6,000.28s and train loss36.30333. The result is only about1.18 points above Frozen Base34.77 and open-answer performance is nearly absent. Static visual insertion alone cannot provide the answer-space/task adaptation required by generative PathVQA; this is direct evidence against treating visual-encoder Prompting as a substitute for the LLM interface.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/prompt_tuning/pathvqa_static_visual_prompt_l17_v20_seed44_20260910`; checkpoint`checkpoints/epoch_3`, summary/predictions under`eval_validation/epoch_3`, report`train_report.json`.

### 2026-09-10 - PathVQA Dual Static Prompt Layer17 V20 + LLM P20 seed44

- Exact experiment: `pathvqa_dual_static_prompt_l17_v20_p20_seed44_20260910`; implementation commit `6bb24d8`. PathVQA train19,654 and complete official Validation6,259 /832 image clusters, seed/data seed44/42,3 epochs and epoch3-only evaluation.
- Controlled method: combine the same Layer17 static visual `V20 x 1024` Prompt at LR1e-4 with an independent static LLM `P20 x 2560` Prompt at LR0.3. There is no question-conditioned retrieval or dynamic Prompt. Trainable parameters are exactly **71,680**.
- Validation Overall: **54.6253**, image-clustered95% CI **[53.1355,55.9817]**; Yes/No / Free-form **88.3840 /20.9636**. Per question type: how5.4264, other7.1429, what16.6405, when0.0000, where54.7677, why4.7619 and yes/no88.3840.
- Training runtime6,111.87s and train loss12.78837. Dual Static recovers the static LLM Prompt regime but is essentially tied with or slightly below the existing Static LLM Prompt Validation result around54.87. Consequently QDPT/Sandwich gains cannot be explained by merely adding trainable tokens to both modalities: the question-conditioned visual retrieval and correctly positioned dynamic evidence Prompt are the substantive additions.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/prompt_tuning/pathvqa_dual_static_prompt_l17_v20_p20_seed44_20260910`; checkpoint`checkpoints/epoch_3`, summary/predictions under`eval_validation/epoch_3`, report`train_report.json`.

### 2026-09-10 - PathVQA QDPT-Lite D768/R256 Sandwich seed44

- Exact experiment: `pathvqa_qdpt_lite_d768_r256_question_q10_l17_p20_s8_av10_sandwich_seed44_20260910`; implementation commit `021e2fc`. PathVQA train19,654 and complete official Validation6,259 /832 image clusters, seed/data seed44/42,3 epochs and epoch3-only evaluation.
- Controlled change: preserve the60.7765 Dense D768 Sandwich architecture exactly, including `[P20; Visual; Z10; Question]`, question-attention-pooled Q10, Layer17 full visual K/V, CA768/16, static `S8+A_v10`, all learning rates and zero-initialized final output. Only replace the dynamic text Prompt head `768->768->2560` with `768->256->2560`, decoupling evidence widthD768 from output-head rankR256.
- Trainable parameters: **6,100,736**, down1,704,448 / **21.84%** from Dense D768's7,805,184 and below Full-Attention LoRA-r8's7,077,888. Training completed1,845 steps in6,616.32s with train loss11.66845; the parameter reduction produces no meaningful runtime saving.
- Validation Overall: **57.4213**, standalone image-clustered95% CI **[55.9702,58.8170]**; Yes/No / Free-form **90.7840 /24.1544**. Per question type: how14.7287, other14.2857, what19.4270, when0.0000, where58.6797, why4.7619 and yes/no90.7840; Free-form question-type macro18.6472.
- Relative to the exact Dense Sandwich seed44 reference60.7765/92.7360/28.9100, R256 loses **3.3552 Overall**,1.9520 Yes/No and4.7556 Free-form, violating the predeclared maximum1-point loss by a wide margin. `where` falls from76.0391 to58.6797 (-17.3594), showing that the compressed output head particularly loses the ability to express spatially selected evidence. Paired significance has not been computed.
- Diagnostics rule out a detached branch or numerical collapse: Validation Cross-Attention delta/query is1.8186, text delta/anchor0.3954, text delta norm56.29, Workspace norm49.02 and visual-attention entropy0.5635. Slot pairwise cosine is0.8065, consistent with a more redundant evidence representation after output compression. The result is numerically almost identical to CoCoOp-style57.4053 despite retaining question-guided visual retrieval, indicating that an R256 output bottleneck prevents the retrieved evidence from being translated into sufficiently rich LLM-space Prompt tokens.
- Conclusion: reject R256 as both the main model and a claimed near-lossless Lite endpoint. Permanently retain the7.805M Dense D768 Sandwich as the final method; do not runR160, additional output ranks or R256 seeds. R256 may appear only as a negative output-rank capacity control demonstrating that retrieval width and LLM-space expression capacity cannot be compressed independently without substantial loss.
- Evaluation timing: TTFT mean0.053372s, weighted TPOT0.020022s/token,49.946 decode tokens/s and request mean0.107931s.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_lite_d768_r256_question_q10_l17_p20_s8_av10_sandwich_seed44_20260910`; checkpoint`checkpoints/epoch_3`, summary/predictions under`eval_validation/epoch_3`, diagnostics in the evaluation summary and report`train_report.json`.
### 2026-09-10 - PathVQA final Dense D768 Sandwich seed45 Validation

- Exact experiment: `pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed45_20260910_1`; implementation commit `02d6fb8`. PathVQA official train19,654 and complete Validation6,259 /832 image clusters, model/data seeds45/42,3 epochs and epoch3-only full evaluation. Test is handled separately by the final suite.
- Configuration is identical to the frozen seed44 Dense D768 Sandwich reference: causal order `[P20; Visual; Z10; Question]`, question-attention-pooled Q10, Layer17 full visual K/V Cross-Attention at D768/16 heads, static visual `S8@3e-5+A_v10@1e-4`, P20 at LR0.3, no dynamic visual write and exactly **7,805,184** trainable parameters. The `_1` suffix only avoids the directory left by the previously interrupted launch; it is not a method variant.
- Validation Overall: **57.2935**, standalone image-clustered95% CI **[55.8265,58.6678]**. Yes/No / Free-form: **90.6880 /23.9949**. Per question type: how12.4031, other14.2857, what20.1727, when0.0000, where53.5452, why4.7619 and yes/no90.6880; Free-form question-type macro17.5281.
- Relative to the exact seed44 Sandwich result60.7765/92.7360/28.9087, seed45 changes Overall by **-3.4830**, Yes/No by-2.0480 and Free-form by-4.9138. The provisional two-seed Overall mean is59.0350; final mean and sample standard deviation must wait for seed46.
- Training completed1,845 steps in6,600.64s with train loss11.37548, versus11.20 for seed44. The divergence appears early rather than only at evaluation: at step200 the P20 norm is377.96 for seed45 versus442.93 for seed44, and at step600 it is486.29 versus637.45. Final P20 / text-anchor / Workspace norms are574.94/471.84/35.50 versus767.82/544.87/46.51 for seed44.
- Diagnostics rule out configuration drift, detachment and memory mismatch. Final visual-attention entropy is0.6467 versus0.5179 for seed44, indicating less concentrated visual selection; final sparse-visual gradient norm is0.01966 versus0.00467 and reaches0.04839 versus0.00537 at step1400, indicating sustained visual-side correction rather than a dead visual path. Question-query and visual-memory mismatch rates are zero, Cross-Attention remains active, and visual output/input ratios are nearly identical.
- Interpretation: the high-rate learned Prompt and Workspace entered a lower-scale, more diffuse-attention optimization trajectory from the first epoch and converged to a worse basin. This is evidence of initialization sensitivity, a known practical risk of soft-Prompt optimization, rather than evidence that the architecture or evaluator changed. The diagnostics identify the trajectory but do not establish a single causal tensor.
- Reporting rule: the paper must use the final three-seed mean +/- sample standard deviation as the primary performance claim. The60.7765 seed44 result may be shown as the best observed run only when explicitly labeled; it must not substitute for the multi-seed estimate. Discuss Prompt initialization sensitivity in Analysis/Limitations and retain the fixed model/data seed protocol for every baseline.
- Evaluation timing: TTFT mean0.053346s, weighted TPOT0.019514s/token,51.245 decode tokens/s and request mean0.106764s.
- Output path: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed45_20260910_1`; checkpoint `checkpoints/epoch_3`, summary/predictions under `eval_validation/epoch_3`, report `train_report.json`.

### 2026-09-10 - Final Dense D768 Sandwich suite complete

- Frozen method for every run: `[P20; Visual; Z10; Question]`, question-attention-pooled Q10, Layer17 full visual K/V Cross-Attention at D768/16 heads, static visual `S8@3e-5+A_v10@1e-4`, P20 at LR0.3, no dynamic visual write,3 epochs, data seed42 and exactly **7,805,184** trainable parameters. Implementation/launcher commit is `02d6fb8`.
- PathVQA seed46 exact experiment `pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed46_20260910`: complete Validation6,259 /832 clusters is **59.3865 Overall /91.5200 Yes-No /27.3452 Free-form**, clustered95% CI **[57.8619,60.7683]**. Per question type: how9.3023, other14.2857, what21.8995, when7.6923, where69.1932, why4.7619 and yes/no91.5200; Free-form macro21.1892. Training took6,657.57s with loss11.39112. Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed46_20260910`.
- PathVQA Validation three-seed final summary for seeds44/45/46: Overall **60.7765/57.2935/59.3865**, mean **59.1522 +/- 1.7528** sample standard deviation; Yes/No **92.7360/90.6880/91.5200**, mean **91.6480 +/- 1.0300**; Free-form **28.9087/23.9949/27.3452**, mean **26.7496 +/- 2.5107**. Seed46 lies between seed44 and45, confirming meaningful initialization sensitivity rather than a deterministic regression in seed45.
- PathVQA official Test was run exactly once on each frozen epoch3 checkpoint. Seed44: **60.4554/92.4152/28.4480**, clustered95% CI[59.1228,61.8567]. Seed45: **56.8983/90.1249/23.6223**, CI[55.5422,58.3625]. Seed46: **59.2945/91.4337/27.1075**, CI[58.0007,60.6613]. Every Test contains6,719 questions /858 image clusters.
- PathVQA Test three-seed summary: Overall mean **58.8827 +/- 1.8141** sample standard deviation; Yes/No mean **91.3246 +/- 1.1491**; Free-form mean **26.3926 +/- 2.4909**. Test preserves the same seed ordering as Validation, so there is no Test-driven model selection. Test output is under each experiment root at `eval_test/epoch_3/pathvqa_summary.json` and the adjacent predictions file.
- PathVQA Test per-type details: seed44 how12.9496, other50.0000, what22.9113, when0.0000, where69.3735, why4.5455; seed45 how9.3525, other50.0000, what19.8468, when0.0000, where52.6682, why0.0000; seed46 how10.7914, other27.7778, what21.2696, when0.0000, where70.9977, why4.5455. The unstable component is concentrated in Free-form and especially `where`, not only binary calibration.
- SLAKE seed44 exact experiment `slake_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed44_20260910`: official Test Overall **76.74**; CLOSED/OPEN **85.41/70.99**; KVQA/VQA **62.17/78.87**; EN/ZH **77.19/76.28**. Training took4,728.36s with loss3.50661. TTFT mean0.067697s, weighted TPOT0.020187s/token and49.537 decode tokens/s. Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed44_20260910`.
- SLAKE seed45 exact experiment `slake_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed45_20260910`: Test Overall **76.65**; CLOSED/OPEN **82.78/72.58**; KVQA/VQA **62.17/78.76**; EN/ZH **76.25/77.06**. Training took4,748.09s with loss3.45488. TTFT mean0.067541s, weighted TPOT0.019939s/token and50.152 decode tokens/s. Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed45_20260910`.
- SLAKE seed46 exact experiment `slake_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed46_20260910`: Test Overall **77.46**; CLOSED/OPEN **83.85/73.21**; KVQA/VQA **62.17/79.69**; EN/ZH **79.08/75.80**. Training took4,743.44s with loss3.60071. TTFT mean0.068100s, weighted TPOT0.020146s/token and49.637 decode tokens/s. Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/dynamic_prompt/slake_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed46_20260910`.
- SLAKE three-seed final summary: Overall **76.74/76.65/77.46**, mean **76.95 +/- 0.44** sample standard deviation; CLOSED **84.01 +/- 1.32**; OPEN **72.26 +/- 1.14**; KVQA **62.17 +/- 0.00**; VQA **79.11 +/- 0.51**; EN **77.51 +/- 1.44**; ZH **76.38 +/- 0.64**. Mean training runtime is4,739.96s, TTFT0.067779s and weighted TPOT0.020091s/token.
- Relative to the prior non-Sandwich QDPT-D768 SLAKE results77.65/76.70/76.74 (mean77.03), the final causal placement changes the mean by only **-0.08** and slightly reduces standard deviation0.54->0.44. The large PathVQA Sandwich gain therefore does not transfer as an accuracy gain to SLAKE, although the final architecture remains stable there.
- Relative to SLAKE Full-Attention LoRA-r8 mean81.82, final Sandwich QDPT remains **-4.87 Overall** while using7.805M versus7.078M trainable parameters. Preserve the established cross-dataset conclusion: PathVQA is near parity on mean Validation, while SLAKE favors LoRA decisively; do not claim universal superiority.
- Suite status: all eight execution units completed successfully: PathVQA seed45/46 train+Validation, all three PathVQA Tests, and SLAKE seed44/45/46 train+official Test. No further final-method training is scheduled.
### 2026-09-11 - Electrical final Dense D768 Sandwich seed47 interrupted run

- Exact experiment: `electrical_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed47_20260911`; implementation commit `1672f24`. Intended protocol is the private electrical dataset, model/data seeds47/42, final `[P20; Visual; Z10; Question]` Dense D768 Sandwich,3 epochs and one private fixed-holdout evaluation.
- Status: **incomplete, no score**. Training reached only step121/1875 (about6.5% of the planned optimizer steps, epoch approximately0.19) after about13.7 minutes. No `train_report.json`, epoch3 checkpoint, `electrical_summary.json` or `selected_result.tsv` exists.
- The captured `train.log` contains finite losses and diagnostics through step120, with loss15.05 at epoch0.16. All main branches are active and finite: shared Workspace gradient0.9993, sparse-visual gradient0.00513, text delta/anchor0.2157, visual-attention entropy0.9814, query and visual-memory mismatch rates0, and static visual write enabled. There is no Python traceback, CUDA exception or model assertion in the captured tail.
- Interpretation: the process ended externally at step121 rather than completing or producing an evaluable checkpoint. Current evidence cannot distinguish SSH/session termination, container lifecycle interruption or a system-level kill; it does not support an architecture or dataset-performance conclusion. Rerun the same target from the beginning when the server is stable, without changing the dataset or hyperparameters.
- Partial output path: `/root/autodl-tmp/Qwen3-VL-modify-test/electrical/outputs/qdpt/electrical_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed47_20260911`; partial `train.log` only.
### 2026-09-11 - PathVQA Static Prompt P20 seed stability study

- Exact completed experiments: existing `pathvqa_prompt_tuning_len20_seed44_20260827` plus new `pathvqa_prompt_tuning_len20_seed45_20260911` and `pathvqa_prompt_tuning_len20_seed46_20260911`; seed45/46 launcher commit `33c0e0d`. All use PathVQA train19,654 and complete official epoch3 Validation6,259, model seeds44/45/46, fixed data seed42,3 epochs, P20 at LR0.3, frozen Qwen3-VL and **51,200** trainable Prompt parameters. No new Test or SLAKE evaluation was run.
- Validation seeds44/45/46: Overall **54.8650/55.0567/55.3124**; Yes/No **89.5680/88.5120/88.7680**; Free-form **20.2616/21.6975/21.9528**.
- Three-seed summary: Overall **55.0780 +/- 0.2244** sample standard deviation with range0.4474; Yes/No **88.9493 +/- 0.5509** with range1.0560; Free-form **21.3040 +/- 0.9117** with range1.6912.
- Training seeds44/45/46: runtime5,969.59/5,931.72/5,899.17s and train loss12.05921/12.29612/12.06836. Mean runtime is5,933.49s. The supplied reports use an older schema with `total_trainable_parameters=null`; the exact51,200 count is independently determined by P20x2,560 and the existing parameter audit, not inferred as zero.
- Pre-registered continuation rule was Static Prompt Overall sample std>=0.5 or range>=1.0. Neither criterion is met (0.2244 and0.4474), so **do not run CoCoOp-style seed45/46** for the proposed universal Prompt-instability claim.
- Interpretation: Static Prompt has somewhat larger component variation than LoRA-r8, especially Free-form, but its aggregate Overall is stable because Yes/No and Free-form shifts partially offset. The current evidence therefore rejects the strong statement that Prompt methods are generally highly seed-sensitive. Final QDPT Sandwich's1.7528 Overall standard deviation is method-specific evidence associated with its higher-capacity conditional retrieval/Prompt pathway, not a demonstrated universal property of Prompt tuning.
- Paper use: a stability table may still report LoRA-r8, Static Prompt and QDPT side by side, but the defensible conclusion is a stability cost of the current conditional QDPT design. Do not frame Static Prompt as unstable or use its subgroup variance to conceal stable Overall performance.
- Output roots: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/prompt_tuning/pathvqa_prompt_tuning_len20_seed44_20260827`, `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/prompt_tuning/pathvqa_prompt_tuning_len20_seed45_20260911` and `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/prompt_tuning/pathvqa_prompt_tuning_len20_seed46_20260911`; checkpoints and summaries under `checkpoints/epoch_3` and `eval_validation/epoch_3`.
### 2026-09-11 - PathVQA CoCoOp-style conditional Prompt seed stability study

- Exact completed experiments: existing `pathvqa_cocoop_style_p20_h160_seed44_20260909` plus new `pathvqa_cocoop_style_p20_h160_seed45_20260911` and `pathvqa_cocoop_style_p20_h160_seed46_20260911`; seed45/46 launcher commit `5415543`. All use PathVQA train19,654 and complete official epoch3 Validation6,259, model seeds44/45/46, fixed data seed42,3 epochs, frozen Qwen3-VL, image-conditioned CoCoOp-style P20/H160, Prompt/Meta-Net LR0.3/3e-4 and exactly **873,120** trainable parameters. No Test or SLAKE evaluation was run.
- Validation seeds44/45/46: Overall **57.4053/56.3988/55.1366**; Yes/No **89.8560/89.5040/88.7040**; Free-form **25.0479/23.3886/21.6656**.
- Three-seed summary: Overall **56.3136 +/- 1.1367** sample standard deviation with range2.2687; Yes/No **89.3547 +/- 0.5903** with range1.1520; Free-form **23.3674 +/- 1.6913** with range3.3823. The best-seed Overall exceeds the mean by1.0917 points.
- Training seeds44/45/46: runtime5,962.33/6,043.88/6,017.43s and train loss11.74265/11.76250/12.05253. Mean runtime is6,007.88s. Seed46's lower Validation accompanies a higher final aggregate train loss, while seed44 and45 have nearly identical train loss despite a1.0065-point score gap; train loss alone is therefore not a reliable seed-selection signal.
- Stability comparison on the same PathVQA Validation protocol: LoRA-r8 Overall std0.0666, Static Prompt P20 std0.2244, CoCoOp-style std1.1367 and final QDPT Sandwich std1.7528. Corresponding known ranges are approximately0.14,0.4474,2.2687 and3.4830. This ordered pattern supports increasing initialization sensitivity from weight-space adaptation/static Prompting to image-conditioned and question-guided dynamic Prompting in the evaluated setup.
- Interpretation boundary: the evidence supports **conditional dynamic Prompt methods can be substantially more seed-sensitive under this frozen Qwen3-VL protocol**. It does not prove that every dynamic Prompt method, dataset or backbone is unstable, nor that parameter count alone causes variance. CoCoOp-style and QDPT differ in conditioning source and architecture, and only three seeds are available.
- Paper use: include a dedicated seed-stability table with per-seed Overall, mean +/- sample std, range and best-minus-mean for LoRA-r8, Static Prompt P20, CoCoOp-style and QDPT Sandwich. Present stability as an explicit cost of sample-conditioned Prompt adaptation and recommend multi-seed reporting; do not use the finding to justify reporting only QDPT seed44.
- Output roots: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/cocoop/pathvqa_cocoop_style_p20_h160_seed44_20260909`, `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/cocoop/pathvqa_cocoop_style_p20_h160_seed45_20260911` and `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/cocoop/pathvqa_cocoop_style_p20_h160_seed46_20260911`; checkpoints and summaries under `checkpoints/epoch_3` and `eval_validation/epoch_3`.

### 2026-09-12 - Private electrical final Prompt comparison seed47

- Protocol: all three completed runs use the unchanged private electrical training data and fixed holdout, model seed47, data seed42,3 epochs, frozen Qwen3-VL backbone and one epoch3 evaluation. Every evaluation reports **954 evaluated /18 skipped** samples. Only aggregate accuracy was supplied; no answer-type breakdown, paired predictions or confidence interval is currently available.
- Static Prompt exact experiment `electrical_static_prompt_p20_seed47_20260911`: P20 at LR0.3, **51,200** trainable parameters, private accuracy **70.06**. Output: `/root/autodl-tmp/Qwen3-VL-modify-test/electrical/outputs/prompt_tuning/electrical_static_prompt_p20_seed47_20260911`; summary under `eval_private/epoch_3/electrical_summary.json`.
- CoCoOp-style exact experiment `electrical_cocoop_style_p20_h160_seed47_20260911`: image-conditioned P20/H160 with Prompt/Meta-Net LR0.3/3e-4, **873,120** trainable parameters, private accuracy **70.88**. Output: `/root/autodl-tmp/Qwen3-VL-modify-test/electrical/outputs/cocoop/electrical_cocoop_style_p20_h160_seed47_20260911`; summary under `eval_private/epoch_3/electrical_summary.json`.
- QDPT exact experiment `electrical_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed47_20260911_1`: final `[P20; Visual; Z10; Question]` Dense D768 Sandwich, **7,805,184** trainable parameters, private accuracy **71.91**. This is a fresh completed run and does not replace the separately recorded interrupted directory without suffix. Output: `/root/autodl-tmp/Qwen3-VL-modify-test/electrical/outputs/qdpt/electrical_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed47_20260911_1`; summary under `eval_private/epoch_3/electrical_summary.json`.
- Descriptive comparison: `Static70.06 < CoCoOp70.88 < QDPT71.91`. QDPT improves by **+1.85** over Static Prompt and **+1.03** over CoCoOp-style. Relative to the previously supplied electrical Full-Attention LoRA-r8 score **70.69**, QDPT is **+1.22**, CoCoOp-style is +0.19 and Static Prompt is -0.63. These are point-estimate differences only and must not be called statistically significant without paired predictions.
- Interpretation: the private electrical task is dominated by visual discrimination with a closed multiple-choice answer space. This matches QDPT's inductive bias: the question retrieves relevant evidence from frozen visual K/V and converts it into an LLM-side dynamic Prompt. The result supports task affinity when the backbone already contains the required visual distinctions and the main bottleneck is question-conditioned evidence selection.
- Claim boundary: do **not** present this result as universal superiority over LoRA or as proof that QDPT adds domain knowledge or stronger multi-step reasoning. Closed answer choices, answer priors and reduced language-generation difficulty may all favor Prompt-space adaptation. Together with near parity on PathVQA and the clear LoRA advantage on SLAKE, the defensible conclusion is that Prompt-space and weight-space adaptation have different task preferences. The proposed mechanism remains an evidence-supported explanation, not an isolated causal finding, until question type, visual difficulty and reasoning depth are evaluated separately.

### 2026-09-13 - PathVQA final-method inference timing audit

- Protocol: arithmetic mean over the three completed seed44/45/46 epoch3 full-Validation summaries, matching the averaging convention used in the paper's SLAKE efficiency table. These are model-generated timing measurements after the evaluator's warmup, not end-to-end service latency.
- Final QDPT Dense D768 Sandwich TTFT is **0.050772/0.053346/0.053235s**, mean **0.052451s**. Weighted TPOT is **0.015883/0.019514/0.020065s/token**, mean **0.018487s/token**.
- Full-Attention LoRA-r8 TTFT is **0.057489/0.057278/0.057887s**, mean **0.057551s**. Weighted TPOT is **0.030869/0.029367/0.030856s/token**, mean **0.030364s/token**.
- Descriptively, QDPT has an8.86% lower mean TTFT and39.12% lower mean TPOT than LoRA-r8 under these recorded PathVQA runs. Hardware/software conditions must be reported as matched before treating this as a controlled speed claim; otherwise present the values as observed efficiency measurements.
- Source summaries: QDPT `pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed44_20260909`, `...seed45_20260910_1`, `...seed46_20260910`; LoRA `pathvqa_lora_full_model_attention_r8_seed44_20260830`, `...seed45_20260904`, `...seed46_20260904`, each under `eval_validation/epoch_3/pathvqa_summary.json`.

### 2026-09-13 - PathVQA unified V20 Sandwich RNG-controlled negative result

- Exact logical experiment: `pathvqa_qdpt_d768_question_q10_l17_p20_unified_v20_sandwich_rng_control_seed44`; launcher commit `cb08fc8`. The controlled change retains the final Dense D768 Sandwich order `[P20; Visual; Z10; Question]`, seed/data seed44/42,3 epochs, question-guided Layer17 visual K/V and downstream RNG initialization, but replaces `S8@3e-5+A_v10@1e-4` with one `V20@1e-4` table. Trainable parameters are **7,807,232**.
- User-reported displayed Validation Overall is approximately **55.70**. The exact unrounded score, Yes/No, Free-form, diagnostics and output path have not yet been supplied and remain pending extraction from the completed summary; do not invent or use unavailable breakdowns.
- Relative point estimates: approximately **-5.08** versus the retained `S8+A_v10` Sandwich seed44 score60.7765, and approximately **-2.82** versus the RNG-controlled unified V20 non-Sandwich score58.5237. By contrast, Sandwich improved the retained dual-rate parameterization from59.5622 to60.7765 (+1.2143), so the position change has opposite effects under the two visual-Prompt parameterizations.
- Interpretation: this result rejects unified V20 as a cosmetic replacement in the final Sandwich architecture. Because downstream initialization is controlled and the text placement flag adds no parameters, the large loss is evidence of a real optimization interaction between visual-Prompt parameterization and causal LLM Prompt placement, not the earlier accidental global-RNG drift. A plausible mechanism is that Sandwich strengthens joint gradients through the visual-token region: the dual-rate form preserves an8-token slow visual basis while allowing the10-token anchor to adapt faster, whereas a single all-fast V20 table has no stable subspace and may co-adapt destructively with P20/Z10. This mechanism is provisional until norm, gradient and attention diagnostics are compared.
- Reporting boundary: the experiment still changes table structure, token count18->20 and learning-rate assignment together, so it cannot isolate which factor causes the interaction. It is sufficient to justify retaining the empirical `S8@3e-5+A_v10@1e-4` design, but not sufficient to claim that unified visual Prompts or20 visual tokens are generally harmful.

### 2026-09-13 - PathVQA GRASP-Qwen embedding-init and dual-LR rescue seed44

- Exact logical experiment: `pathvqa_grasp_qwen_adapted_embedding_init_dual_lr_n4_h512_seed44`; commit `bae0965`. Dataset PathVQA, model/data seeds44/42, three epochs and complete official Validation evaluation.
- Controlled change relative to the formally usable GRASP reimplementation39.7508: retain N=4, h=512, Entmax-1.5, one generated global Prompt, raw-question frozen-LLM encoding, post-merger spatial blocks and paper-order `[Prompt, Visual, Question]`; initialize the four Prompt prototypes from frozen Qwen token-embedding rows instead of Gaussian std0.02, optimize prototypes at LR0.3 with no weight decay, and retain routing projections at LR1e-4 with weight decay0.01.
- User-reported displayed Validation Overall: **42.40**, approximately **+2.65** over the Gaussian/shared-LR paper-order reproduction39.7508. Exact unrounded score, Yes/No, Free-form, diagnostics and output path have not yet been supplied; do not invent unavailable values.
- Correction from the subsequently supplied complete summary and diagnostics: exact Validation is **42.4029 Overall /76.2240 Yes-No /8.6790 Free-form**. Training runtime is6,626.07s, aggregate train loss13.88198, and epoch-window loss means are16.4003/13.0640/12.2497. Prompt norm grows from a first-window mean33.86 to80.40 in the last window and87.95 in the final record; prototype norm grows72.16->180.86 and ends183.07. Late routing is active and sparse: entropy0.5082, max weight0.6921 and zero fraction0.2708; projection gradient norm remains about0.9997 while Prompt-prototype gradient norm is0.0220. Output path: `pathvqa/outputs/grasp/pathvqa_grasp_qwen_adapted_embedding_init_dual_lr_n4_h512_seed44_20260913`.
- Interpretation: Qwen-native Prompt initialization and Prompt-specific optimization recover a measurable part of the loss, confirming that direct transfer of the original Prompt scale was mismatched. The result remains approximately12.47 points below Static Prompt54.8650, so scale mismatch is not the dominant explanation for GRASP's failure. Do not treat longer training or a still larger Prompt LR as the next isolated test.
- Next controlled hypothesis: quantify and then remove or gate the fixed 2D sinusoidal position encoding. Its theoretical norm at hidden size2560 is about35.8, while the prior run logged position-added visual-block norms around40-44, so routing K may be dominated by coarse quadrant identity rather than image semantics. Keep the successful embedding initialization and dual-LR settings fixed while changing only positional encoding.

### 2026-09-13 - PathVQA GRASP-Qwen no-position rescue seed44

- Exact logical experiment: `pathvqa_grasp_qwen_adapted_no_position_n4_h512_seed44`; commit `9994463`. Dataset PathVQA, model/data seeds44/42, three epochs and complete official Validation evaluation.
- Controlled change relative to the42.40 embedding-init/dual-LR rescue: remove the fixed 2D sinusoidal position encoding before the visual key projection. N=4, h=512, Entmax-1.5, embedding-row Prompt initialization, Prompt/projection LR0.3/1e-4, one global Prompt, raw-question frozen-LLM encoding and `[Prompt, Visual, Question]` remain unchanged.
- User-reported displayed Validation Overall: **43.92**, approximately **+1.52** over42.40 and **+4.17** over the formally usable39.7508 reproduction. Exact unrounded score, answer-type breakdowns, diagnostics and output path remain pending extraction.
- Correction from the subsequently supplied complete summary and diagnostics: exact Validation is **43.9208 Overall /79.0400 Yes-No /8.9024 Free-form**. Relative to42.4029, the exact changes are **+1.5179 Overall /+2.8160 Yes-No /+0.2234 Free-form**, so almost all benefit is confined to closed questions. Training runtime is6,701.01s, aggregate train loss14.05970, and epoch-window loss means are16.5403/13.2487/12.4597. Prompt norm grows36.98->79.03 and ends91.17; prototype norm grows77.92->172.46 and ends174.45, ruling out continued Prompt under-scaling. Raw visual-block norm is21.98 early,22.54 late and23.05 final. Late routing becomes less sparse than the position-encoded run (entropy0.6294 vs0.5082, max weight0.5959 vs0.6921, zero fraction0.1458 vs0.2708), although both final records select one dominant region at about0.81. Projection gradients remain near the clipping boundary at0.9995 while Prompt gradients remain nonzero0.0287. Output path: `pathvqa/outputs/grasp/pathvqa_grasp_qwen_adapted_no_position_n4_h512_seed44_20260913`.
- Refined interpretation: removing position encoding improves Validation despite slightly worse training loss throughout, suggesting reduced positional overfitting rather than easier optimization. It does not repair open-form generation. The decreasing epoch-window loss and continued Prompt-norm movement mean convergence is not established, but epoch3-only evaluation cannot show whether Validation is still rising. Evaluate the already-saved epoch1/2 checkpoints before committing to a new10/20-epoch run.
- Subsequent checkpoint evaluation correction: the existing no-position epoch1/2/3 checkpoints score **42.1793/43.4414/43.9208 Overall**, **77.6320/78.5280/79.0400 Yes-No**, and **6.8283/8.4556/8.9024 Free-form**. Epoch2 per-type scores are how5.4264, other0, what5.7300, when0, where27.3839, why0 and yes/no78.5280; image-clustered95% CI[42.06,44.77]. Epoch2 timing is TTFT0.068446s and TPOT0.020189s/token. Output summaries are under the same run's `eval_validation/epoch_1`, `epoch_2`, and `epoch_3` directories.
- Convergence conclusion: Validation improves monotonically through epoch3, directly confirming incomplete three-epoch convergence for this adapted GRASP configuration. Gains diminish from **+1.2621** Overall between epochs1-2 to **+0.4794** between epochs2-3; Free-form gains similarly diminish from+1.6273 to+0.4468. Thus additional optimization is justified before structural modification, but the observed trajectory alone does not support expecting the approximately10.95-point gap to Static Prompt to disappear. A fresh longer run is required because the existing three-epoch linear scheduler has already decayed its LR to zero; continuing epoch3 in place is not a valid long-horizon test.

### 2026-09-13 - Failed PathVQA GRASP-Qwen no-position 10-epoch marathon seed44

- Exact logical experiment: `pathvqa_grasp_qwen_adapted_no_position_marathon10_n4_h512_seed44`; commit `f5cbaae`. Controlled change from the43.9208 three-epoch run was only the training/scheduler horizon from3 to10 epochs; architecture, initialization, Prompt/projection LR0.3/1e-4, seed and data protocol were retained.
- Status: **failed due to numerical divergence and manually stopped at approximately epoch5.82**. No valid final Validation score exists. Checkpoints epoch1-5 were written, but epoch2 onward must be treated as suspect or invalid until finite-state inspection; epoch3-5 were created after diagnostics had already become non-finite.
- Evidence: epoch1 logged loss mean17.4057, first66.75, last14.89 and minimum13.59. During epoch2 the logged mean becomes122,678.63, followed by reported zeros; epochs3-6 show only0.0. The zeros are not convergence: latest diagnostics at epochs5.692-5.822 report NaN global Prompt norm, prototype norm, routing entropy, maximum weight and both Prompt/projection gradient norms.
- Interpretation: extending the linear scheduler horizon while retaining Prompt LR0.3 materially changes the optimization exposure. In the successful3-epoch run, the high Prompt LR decays to zero quickly; in the10-epoch schedule it remains large for much longer and causes runaway non-finite Prompt/projection state during epoch2. This failed run does not test whether longer GRASP training improves generalization. Any replacement must reduce or cap cumulative Prompt optimization, add explicit finite guards, and preserve the failed run as negative evidence rather than evaluating corrupted checkpoints.
- Interpretation: the large fixed positional signal was mildly harmful, supporting the hypothesis that it competed with real visual semantics, but it was not the dominant failure. Even after correcting initialization/optimization scale and removing positional encoding, GRASP remains approximately10.95 points below Static Prompt54.8650. The next high-value axis is output capacity: test whether collapsing all routed regions into one static-prototype Prompt is the principal bottleneck before spending on a long schedule.

### 2026-09-14 - PathVQA Sandwich Learned Query capacity-matched control seed44

- Exact logical experiment: `pathvqa_qdpt_d768_learned_q10_l17_p20_s8_av10_sandwich_seed44`; implementation commit `a4bf3ba`. Dataset PathVQA, model/data seeds44/42, three epochs and complete official Validation evaluation.
- Controlled change: retain the final D768 Sandwich architecture, Layer17 full visual K/V, Cross-Attention, `P20`, `Z10`, `S8+A_v10`, `[P20; Visual; Z10; Question]`, optimizer and all learning rates. Replace only the question-attention-pooling score projection `workspace_text_score_projection[10,2560]` with an equal-size learned static query table `learned_static_query[10,2560]`. Both methods contain exactly **7,805,184** trainable parameters.
- User-reported displayed Validation result: **59.05 Overall /90.88 Yes-No /27.31 Free-form**. The exact unrounded summary values, diagnostics and unique output directory have not yet been supplied; record these displayed values as rounded and do not invent unavailable precision or significance statistics.
- Same-seed comparison with the final question-guided Sandwich result60.7765/92.7360/28.9087 gives approximate changes of **-1.73 Overall /-1.86 Yes-No /-1.60 Free-form**. Because parameter count, visual evidence path, Prompt placement and training protocol are matched, the loss cannot be attributed to lower adapter capacity or removal of visual K/V access.
- Conclusion: current-question conditioning contributes beyond a generic learned-query visual aggregator in the final architecture. The control strengthens the mechanism claim that QDPT performs question-directed retrieval rather than merely adding learned visual queries. This is a single-seed controlled effect, so report it as a seed44 capacity-matched ablation and do not claim cross-seed stability or statistical significance until paired predictions are available.

### 2026-09-14 - PathVQA Prompt-placement controls seeds45/46

- Exact experiments: `pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_all_after_visual_seed45_20260914`, `...all_after_visual_seed46_20260914`, `...reversed_sandwich_seed45_20260914`, and `...reversed_sandwich_seed46_20260914`; launcher commit `015987f`. All use PathVQA train19,654 and complete official Validation6,259, model seeds45/46, data seed42,3 epochs and epoch3-only evaluation. Each retains the final D768 modules, initialization rule, optimizer and exactly **7,805,184** trainable parameters; only the causal order of `P20`, visual tokens and `Z10` differs.
- All-after-visual `[Visual; P20; Z10; Question]`: seed45 **58.4119 Overall /90.6880 Yes-No /26.2285 Free-form**, runtime6,585.32s, train loss12.42346; seed46 **59.2267/91.7440/26.8028**, runtime6,584.64s, train loss11.57391. Output roots: `pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_all_after_visual_seed45_20260914` and `...seed46_20260914`.
- Reversed Sandwich `[Z10; Visual; P20; Question]`: seed45 **58.4119 Overall /90.5920 Yes-No /26.3242 Free-form**, runtime6,576.38s, train loss11.37710; seed46 **59.0989/91.2320/27.0581**, runtime6,586.97s, train loss11.35209. Output roots: `pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_reversed_sandwich_seed45_20260914` and `...seed46_20260914`.
- Final diagnostics for all-after seed45/46 respectively: P20 norm614.59/649.13, text-anchor norm561.47/558.11, Z10 norm48.45/52.62, visual-attention entropy0.6850/0.5916, Cross-Attention delta/query1.0492/0.9807, text delta/anchor0.5494/0.5081, slot cosine0.6055/0.8203 and sparse-visual gradient0.00504/0.00568. Reversed seed45/46: P20 norm658.98/697.10, text-anchor norm613.80/567.66, Z10 norm46.70/44.00, entropy0.5528/0.5784, Cross-Attention delta/query1.1876/1.9119, text delta/anchor0.4322/0.7244, slot cosine0.7773/0.9063 and sparse-visual gradient0.02334/0.01175. All branches remain finite and active; these endpoints do not support a single monotonic norm-based explanation of accuracy.
- Three-seed aggregates using the previously completed seed44 controls: final Sandwich `[P20; Visual; Z10; Question]` is **59.1522 +/- 1.7528 Overall**, **91.6480 +/- 1.0300 Yes-No**, and **26.7496 +/- 2.5107 Free-form**; all-after is **58.9658 +/- 0.4799**, **91.3493 +/- 0.5763**, and **26.6752 +/- 0.3985**; reversed is **58.5450 +/- 0.5008**, **91.1040 +/- 0.4615**, and **26.0796 +/- 1.1211**. Values are mean +/- sample standard deviation; the final Sandwich statistics retain the existing calculation from the unrounded source summaries, whereas the newly supplied placement values are available only at four-decimal display precision.
- Same-seed Overall differences for all-after minus final Sandwich are **-1.5178/+1.1184/-0.1598** at seeds44/45/46; reversed minus final Sandwich gives **-2.6522/+1.1184/-0.2876**. The ranking therefore changes with initialization. The mean Sandwich advantages are only0.1864 over all-after and0.6071 over reversed, both much smaller than the Sandwich standard deviation.
- Correction to the seed44-only interpretation recorded on2026-09-10: Prompt placement clearly changes optimization and can have a large effect for one initialization, but the claim that the Sandwich ordering is stably superior is not supported. Retain Sandwich as the configuration selected on seed44 Validation before these replications and already frozen for final Test/SLAKE evaluation; switching now would be post-hoc selection. In the paper, describe placement as an initialization-sensitive design choice, report all three seeds, and do not claim a universal causal-order mechanism without paired multi-seed uncertainty analysis. Per-question-type and clustered-CI fields were not present in the supplied extraction.

### 2026-09-14 - PathVQA baseline official Test evaluation

- Protocol: inference-only evaluation of the frozen epoch3 checkpoints on the official PathVQA Test split. No model was retrained and no Test result was used for architecture or checkpoint selection. Each summary is stored under its experiment root at `eval_test/epoch_3/pathvqa_summary.json`.
- Static Prompt P20 exact experiments `pathvqa_prompt_tuning_len20_seed44_20260827`, `pathvqa_prompt_tuning_len20_seed45_20260911`, and `pathvqa_prompt_tuning_len20_seed46_20260911` obtain Test Overall **55.8268 / 55.9161 / 56.4965**, mean **56.0798 +/- 0.3636** sample standard deviation. Output roots are under `pathvqa/outputs/prompt_tuning/`. Only Overall and summary paths were supplied in this extraction; Yes/No, Free-form, per-type and clustered-CI values remain to be read from the saved summaries.
- CoCoOp-style P20/H160 exact experiments `pathvqa_cocoop_style_p20_h160_seed44_20260909`, `pathvqa_cocoop_style_p20_h160_seed45_20260911`, and `pathvqa_cocoop_style_p20_h160_seed46_20260911` obtain Test Overall **57.7467 / 57.0323 / 56.0798**, mean **56.9529 +/- 0.8363** sample standard deviation. Output roots are under `pathvqa/outputs/cocoop/`. Only Overall and summary paths were supplied in this extraction; other saved breakdowns remain pending extraction.
- Full-Attention LoRA-r8 exact experiments `pathvqa_lora_full_model_attention_r8_seed44_20260830` and `pathvqa_lora_full_model_attention_r8_seed45_20260904` obtain Test Overall **59.6815 / 59.6369**, provisional two-seed mean **59.6592 +/- 0.0315**. Their output roots are under `pathvqa/outputs/lora/`. Seed46 has an `eval_test_epoch_3.log` but no `eval_test/epoch_3/pathvqa_summary.json`, so it is **incomplete/failed and must not enter the three-seed aggregate** until separately diagnosed or rerun.
- For context, the already frozen QDPT Sandwich Test mean is **58.8827 +/- 1.8141**. The current complete three-seed Test means put Static Prompt at56.0798 and CoCoOp-style at56.9529; the provisional two-seed LoRA mean is59.6592. Final QDPT-versus-LoRA Test comparison remains pending LoRA seed46.
- Completion correction: `pathvqa_lora_full_model_attention_r8_seed46_20260904` has now completed inference-only evaluation on all **6,719 Test questions /858 image clusters** from its frozen epoch3 checkpoint. Displayed Test result is **59.67 Overall /91.6716 Yes-No /27.61 Free-form**. Per-type scores are how12.2302, other50.0000, what21.4520, when0.0000, where72.3898, why4.5455 and yes/no91.6716. Standalone image-clustered95% CI is **[58.29,61.09]**. Timing is TTFT mean0.055708s, p500.054451s and p950.056733s; TPOT0.030822s/token or32.444 tokens/s. Summary path: `pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r8_seed46_20260904/eval_test/epoch_3/pathvqa_summary.json`.
- The preceding provisional status is superseded. Using the displayed seed46 Overall precision, LoRA-r8 Test seeds44/45/46 are **59.6815 /59.6369 /59.67**, with approximate mean **59.6628 +/- 0.0232** sample standard deviation. Relative to QDPT Sandwich Test mean58.8827, the descriptive LoRA mean advantage is approximately **0.78 points**; exact final aggregation should use the unrounded seed46 value from the saved summary.

### 2026-09-14 - PathVQA Learned Query capacity-matched multi-seed completion

- Exact experiments: `pathvqa_qdpt_d768_learned_q10_l17_p20_s8_av10_sandwich_seed44_20260913`, `...seed45_20260914`, and `...seed46_20260914`; implementation/launcher commit `b9eb353`. All use PathVQA train19,654 and complete Validation6,259 /832 image clusters, model seeds44/45/46, data seed42,3 epochs and epoch3-only evaluation. Each has exactly **7,805,184** trainable parameters and differs from final QDPT only by replacing question-attention-pooled Q10 with a capacity-matched learned static `10x2560` query table while retaining the common `2560->768` projection, full Layer17 visual K/V and `[P20; Visual; Z10; Question]` order.
- Seed44: **59.0510 Overall /90.8800 Yes-No /27.3133 Free-form**, clustered95% CI[57.4992,60.5101]. Per type: how10.0775, other14.2857, what21.9388, when0, where68.7042, why4.7619 and yes/no90.8800. Runtime6,534.89s and train loss11.34226.
- Seed45: **57.7249 /90.1120 /25.4308**, CI[56.2102,59.1680]. Per type: how6.2016, other7.1429, what20.9184, when0, where62.3472, why0 and yes/no90.1120. Runtime6,328.49s and train loss11.50538.
- Seed46: **58.1882 /89.4080 /27.0581**, CI[56.8115,59.5986]. Per type: how6.9767, other14.2857, what21.8603, when7.6923, where68.2152, why0 and yes/no89.4080. Runtime6,321.64s and train loss11.45018.
- Learned Query three-seed Overall is **58.3214 +/- 0.6730** sample standard deviation. Against question-guided QDPT's matched seeds60.7765/57.2935/59.3865, Learned Query minus QDPT is **-1.7255/+0.4314/-1.1983**, with mean difference **-0.8308**. Question guidance wins on the mean and two of three seeds, but seed45 reverses the ordering; this supports an average benefit under matched capacity, not a seed-invariant mechanism claim.
- Output roots are under `pathvqa/outputs/dynamic_prompt/` using the exact experiment names above; summaries are at `eval_validation/epoch_3/pathvqa_summary.json`. Per the frozen plan, no Learned Query SLAKE or Test run is scheduled.

### 2026-09-14 - Controlled QDPT versus LoRA-r8 training-throughput benchmark

- Exact logical target: `pathvqa_qdpt_lora_training_throughput_benchmark`; commit `b9eb353`; NVIDIA GeForce RTX5090. Both methods use the same PathVQA data order, model/data seed44/42, BF16, dynamic resolution, microbatch1, gradient accumulation32 and effective batch32. Each receives20 optimizer-step warmup followed by100 timed optimizer steps; evaluation, checkpoint saving and method-specific diagnostics are disabled. The timed windows process the same **3,200 samples and1,202,879 post-merger visual tokens**.
- QDPT exact run `pathvqa_qdpt_d768_sandwich_throughput_w20_t100_seed44_20260914`: elapsed **438.0684s**,4.3807s/optimizer-step, **7.3048 samples/s** and2,745.87 visual tokens/s. CUDA peak allocated/reserved memory is **15.805/22.572 GiB**. Extrapolated pure three-epoch training time is2.245h. Report: `pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_sandwich_throughput_w20_t100_seed44_20260914/throughput_report.json`.
- Full-Attention LoRA-r8 exact run `pathvqa_lora_full_attention_r8_throughput_w20_t100_seed44_20260914`: elapsed **824.0839s**,8.2408s/optimizer-step, **3.8831 samples/s** and1,459.66 visual tokens/s. CUDA peak allocated/reserved memory is **19.317/24.914 GiB**. Extrapolated pure three-epoch training time is4.223h. Report: `pathvqa/outputs/lora/pathvqa_lora_full_attention_r8_throughput_w20_t100_seed44_20260914/throughput_report.json`.
- Under this controlled short-run protocol, QDPT is **1.881x faster**, uses **3.512 GiB /18.18% less peak allocated memory**, and uses2.342 GiB /9.40% less peak reserved memory. Identical sample and visual-token counts rule out workload volume as the source of the difference.
- Claim boundary: this supports a controlled training-throughput and memory-efficiency claim, not an exact wall-clock claim for complete runs. The2.245h/4.223h values are linear extrapolations that omit evaluation, checkpoint I/O and startup; report measured100-step throughput as primary and label extrapolated totals explicitly.

### 2026-09-21 - PathVQA QDPT seed44/45 inference-only P20 and text-anchor swaps

- Exact diagnostic target: `pathvqa_qdpt_stage1_component_swaps`; implementation commits `a2a1734`, `94a0c99` and `1d7d82d`. Dataset is the complete PathVQA Validation split with **6,259 questions /832 image clusters**. No training or checkpoint modification was performed. Each variant loads one complete final Dense D768 Sandwich epoch3 checkpoint as the receiver and replaces exactly one named tensor from the other seed checkpoint after strict shape auditing.
- Receiver seed44 baseline is **60.7765 Overall /92.7360 Yes-No /28.9087 Free-form**. `P20_45 + rest_44` obtains **54.2898 /85.8240 /22.8462**, changes **-6.4867 /-6.9120 /-6.0625**, and has variant-only/baseline-only correct counts170/576, exact McNemar `p=2.04e-52`, clustered paired95% CI **[-7.3829,-5.5346]**. Per-type changes include what-4.7096 and where-16.1369.
- `A_t10_45 + rest_44` obtains **53.0276 Overall /87.6480 Yes-No /18.5067 Free-form**, changes **-7.7488 /-5.0880 /-10.4020**, and has variant-only/baseline-only counts162/647, exact McNemar `p=2.35e-69`, paired95% CI **[-8.6717,-6.8249]**. Per-type changes include what-7.3783 and where-32.2738.
- Receiver seed45 baseline is **57.2935 Overall /90.6880 Yes-No /23.9949 Free-form**. `P20_44 + rest_45` obtains **55.0727 /88.2560 /21.9847**, changes **-2.2208 /-2.4320 /-2.0102**, and has variant-only/baseline-only counts167/306, exact McNemar `p=1.65e-10`, paired95% CI **[-2.9753,-1.4722]**. Its where score changes **+3.1785** despite the significant aggregate loss.
- `A_t10_44 + rest_45` obtains **49.3849 Overall /82.6880 Yes-No /16.1774 Free-form**, changes **-7.9086 /-8.0000 /-7.8175**, and has variant-only/baseline-only counts268/763, exact McNemar `p=1.39e-55`, paired95% CI **[-8.9320,-6.8881]**. Per-type changes include how-9.3023, what-6.0440 and where-19.0709.
- Interpretation: neither the better seed44 P20 nor its text anchor transfers as an independently superior component. All four cross-seed replacements significantly harm their receiver, and both directions of the text-anchor swap collapse by approximately7.8 points. This is evidence of strong seed-specific co-adaptation between the static/text-anchor coordinate system and the remaining trained generator, not evidence that one isolated donor tensor is the primary cause of the original3.483-point seed gap. The asymmetric P20 results and seed44-P20 where gain indicate some transferable spatial bias, but it is outweighed by broken global compatibility.
- Scope boundary: these swaps are causal compatibility diagnostics, not fair deployable models and not candidates for the main performance table. The subsequently added `Visual18` bidirectional swap was not present in this completed run and remains pending. Timing is not interpreted because matched isolated-GPU conditions were not established for this diagnostic run.
- Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_stage1_component_swaps_seed44_45_20260921`; detailed paired reports are `receiver_seed44/conditioning_mismatch_comparison.{json,tsv}` and `receiver_seed45/conditioning_mismatch_comparison.{json,tsv}`.

### 2026-09-22 - PathVQA QDPT seed44/45 inference-only Visual18 swaps

- This is an explicit continuation of the 2026-09-21 component-swap diagnostic above; it does not revise or replace the four earlier P20/text-anchor results. Exact target: `pathvqa_qdpt_stage1_component_swaps`; Visual18 implementation commit `ca611c4`, restart-safe orchestration commit `67b46ea`. Dataset is the complete PathVQA Validation split with **6,259 questions /832 image clusters**. No training or checkpoint modification was performed. `Visual18` atomically replaces the complete Layer17 static visual Prompt state `S8+A_v10` from the other seed while retaining every other receiver parameter.
- Receiver seed44 baseline is **60.7765 Overall /92.7360 Yes-No /28.9087 Free-form**. `Visual18_45 + rest_44` obtains **60.4729 /92.8000 /28.2387**, changes **-0.3036 /+0.0640 /-0.6701**, and has variant-only/baseline-only correct counts24/43, exact McNemar `p=0.02712`, clustered paired95% CI **[-0.5578,-0.0474]**. Per-question-type changes are how-0.7752, other0, what-0.5102, when0, where-1.7115, why0 and yes/no+0.0640.
- Receiver seed45 baseline is **57.2935 Overall /90.6880 Yes-No /23.9949 Free-form**. `Visual18_44 + rest_45` obtains **57.0858 /90.6560 /23.6120**, changes **-0.2077 /-0.0320 /-0.3829**, and has variant-only/baseline-only correct counts39/52, exact McNemar `p=0.20817`, clustered paired95% CI **[-0.5212,+0.0960]**. Per-question-type changes are how-1.5504, other0, what-0.3925, when0, where0, why0 and yes/no-0.0320.
- The mean absolute Overall loss of the two Visual18 swaps is only **0.2556**, versus **4.3537** for P20 and **7.8287** for the text anchor. The original seed44-seed45 baseline gap is3.4830 points; after opposite-direction Visual18 replacement it remains3.3871 points, approximately97% of the original gap. Thus the endpoint `S8+A_v10` visual Prompt is highly portable across these seeds and does not explain the observed multi-seed instability. The one direction with `p<0.05` has a small practical effect concentrated in Free-form and does not alter this conclusion.
- Interpretation boundary: this result excludes the saved Visual18 tensors as the dominant source of the seed gap; it does not prove that all visual adaptation or the frozen visual representation is irrelevant. The severe P20/anchor swap losses still establish text-side coordinate co-adaptation, but swaps alone cannot identify P20, anchor or the remaining dynamic generator as the unique causal source. Continue diagnosis on text-side initialization and joint optimization trajectory rather than redesigning the lightweight visual Prompt first.
- Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_stage1_component_swaps_seed44_45_20260921_1`; detailed paired reports are `receiver_seed44/conditioning_mismatch_comparison.{json,tsv}` and `receiver_seed45/conditioning_mismatch_comparison.{json,tsv}`.

### 2026-09-22 - PathVQA frozen same-seed Static P20 stabilization control (stopped negative route)

- Exact suite target: `pathvqa_qdpt_frozen_static_p20_sandwich_seeds44_45`; implementation commit `a8219a6`. Controlled change from final Dense D768 Sandwich QDPT: initialize the LLM-side P20 from the matching seed's independently trained Static Prompt epoch3 checkpoint and freeze only P20, while reinitializing and training Visual18, A_t10 and the complete question-conditioned dynamic branch under the original PathVQA three-epoch/data-seed42 protocol. Trainable parameters are **7,753,984** instead of7,805,184. No Test evaluation was run.
- Seed45 completed as `pathvqa_qdpt_d768_question_q10_l17_p20_staticinit_frozen_s8_av10_sandwich_seed45_20260922`. Complete Validation6,259 /832 image clusters is **55.0248 Overall /89.8880 Yes-No /20.2616 Free-form**, image-clustered95% CI **[53.56,56.38]**. Per question type: how6.9767, other7.1429, what18.3673, when0.0000, where38.1418, why4.7619 and yes/no89.8880. TTFT mean0.087140s, TPOT0.034715s/token (28.806 tokens/s), request latency mean0.174061s.
- Against the original jointly trained QDPT seed45 result57.2935/90.6880/23.9949, freezing the pretrained P20 loses **2.2687 Overall**,0.8000 Yes/No and3.7333 Free-form; `where` falls15.4034 points. It is also effectively tied with the standalone Static P20 seed45 Overall55.0567 (**-0.0319**), so the retrained visual/dynamic pathway recovers no aggregate QDPT gain under this intervention.
- Seed45 output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_staticinit_frozen_s8_av10_sandwich_seed45_20260922`; predictions and summary are under `eval_validation/epoch_3`.
- Seed44 did not begin training and has **no score**. Exact attempted experiment: `pathvqa_qdpt_d768_question_q10_l17_p20_staticinit_frozen_s8_av10_sandwich_seed44_20260922`. The older standalone Static P20 seed44 checkpoint stores no seed metadata, so the strict loader rejected it with `ValueError: Static Prompt seed must match the QDPT model seed: checkpoint=None model=44`. This is a checkpoint-schema compatibility failure, not model divergence. Partial output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_staticinit_frozen_s8_av10_sandwich_seed44_20260922`; `train.log` only.
- Decision: **close this stabilization route without repairing the legacy-loader compatibility and without rerunning seed44 or adding seed46**. One completed seed cannot estimate variance, so this experiment does not prove whether freezing P20 would reduce multi-seed standard deviation. It is nevertheless sufficient for the predeclared performance gate: the2.2687-point loss greatly exceeds the allowed0.30-point mean degradation, and the result collapses to the Static Prompt baseline. The evidence rejects treating P20 as a separately pretrained, frozen stable base; QDPT's gain requires joint adaptation among P20, A_t and the conditional visual/text pathway.

### 2026-09-22 - PathVQA Dense Sandwich dynamic-branch late start seeds45/44 (stable but lower route rejected)

- Exact target: `pathvqa_qdpt_dynamic_late_start_sandwich_seeds45_44`; implementation commits `42e1676` and test-fixture correction `2a0014d`. Both runs use complete PathVQA train and Validation6,259 /832 image clusters, model seeds45 then44, data seed42,3 epochs and epoch3-only Validation. Structure, initialization, Prompt counts/order, base learning rates and the global3% warmup plus linear-decay scheduler match final Dense D768 Sandwich QDPT; no pretrained Static P20 was loaded and no Test evaluation was run.
- Controlled change: write the text dynamic Prompt as `D=A_t+g(t)Delta_theta(I,q)`. For the first10% of optimizer steps (`ceil(0.10*1845)=185`) use `g=0`; P20, A_t10 and Visual18 continue training, while the **7,709,952** dynamic-generator parameters have gradients set to `None` before AdamW so parameters, optimizer state and weight decay do not advance. At zero-based step185 set `g=1` and resume the original joint update without restarting the scheduler or adding steps.
- Seed45 exact experiment `pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_dynamic_late_start10_seed45_20260922`: **57.8048 Overall**, versus original same-seed57.2935, a **+0.5113** recovery. The suite reports two-seed Free-form mean25.1595; together with seed44's integer-consistent24.5692 this implies seed45 **25.7498 Free-form**, approximately+1.7549 over the original23.9949. Its Yes/No is mathematically reconstructed as89.9520 from the reported Overall/Free-form and known3125/3134 split denominators, approximately-0.7360 from the original90.6880. Direct seed45 CI, per-question-type rows, timing and summary printout were not supplied and remain pending extraction. Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_dynamic_late_start10_seed45_20260922`.
- Seed44 exact experiment `pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_dynamic_late_start10_seed44_20260922`: **57.2136 Overall /89.9520 Yes-No /24.5692 Free-form**, clustered95% CI **[55.71,58.61]**. Per type: how6.9767, other7.1429, what19.9372, when0, where61.3692, why4.7619 and yes/no89.9520. Against original same-seed60.7765/92.7360/28.9087, changes are **-3.5629 Overall /-2.7840 Yes-No /-4.3395 Free-form**; `where` falls14.6699 points. TTFT mean0.086967s, TPOT0.034364s/token (29.100 tokens/s), request latency mean0.171623s. Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/dynamic_prompt/pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_dynamic_late_start10_seed44_20260922`.
- Two-seed Overall changes from original to late-start are seed44 **-3.5629** and seed45 **+0.5113**. The mean falls from **59.0350 to57.5092 (-1.5258)**, while the absolute seed gap contracts from3.4830 to **0.5912**, an83.03% reduction. Free-form mean falls from26.4518 to **25.1595 (-1.2923)**. Both late-start seeds have the same89.9520 Yes/No point estimate; the remaining gap is concentrated in Free-form.
- Pre-registered decision: seed45 passed its preliminary Overall/Free-form gate and genuinely improved, so seed44 was correctly run. The two-seed route nevertheless fails the required mean58.7350 and Free-form mean25.9518 despite passing the maximum1.50 gap. **Reject the10% late-start intervention and do not run seed46, scan the delay ratio, add regularization, or evaluate Test.** The smaller variance is produced mainly by destroying the strong seed44 trajectory, exactly the prohibited failure mode.
- Mechanistic interpretation: delaying the dynamic branch materially changes which basin each seed reaches and can help the weak seed45, so simultaneous static/dynamic startup plausibly contributes to initialization sensitivity. It is not the sole cause and a fixed10% delay is not a usable stabilization solution: it removes3.56 points from seed44 and1.53 points from the two-seed mean. Boundary audit values from `dynamic_late_start_audit.jsonl` (parameter hash equality, zero activation residual, gradients, loss and attention entropy) have not yet been supplied; implementation fail-fast checks had to pass for both runs to reach evaluation, but exact diagnostic values remain pending extraction.

### 2026-09-23 - PathVQA V0 visual selection and question offset seed44

- Exact experiment: `pathvqa_v0_visual_selection_offset_seed44`; implementation commits `87aa5dc` and `b3c7c7a`. Complete official PathVQA Validation **6,259 questions /832 image clusters**, model seed44, data seed42, three training epochs, fixed epoch3 checkpoint and one Validation evaluation. No Test or other seed was run.
- Controlled new method: frozen Qwen3-VL backbone with trainable embedding-row P20 and code-index17 Visual18 (`S8+A_v10`), true-question-only width128 residual depthwise-k3/pointwise context and attention pooling, independent code-index5/11/17 Q/K maps, three summaries over the **same native post-merger Value**, question-conditioned layer weights and three64-wide blocks, then a token-shared width192 ADePT-style residual on real question embeddings. The legacy QDPT dynamic generator and its Z10 tokens are absent. Offset output weights initialize `Normal(0,1e-4)` with zero bias. The completed run passed the launcher preflight and the model's per-group fail-fast parameter check: **2,356,675 trainable parameters** (P20 51,200; Visual18 18,432; question context 345,088; maps 448,896; layer condition 507,267; offset 985,792).
- Validation: **55.6479 Overall** (displayed 55.65), **89.6640 Yes/No** (displayed 89.66) and displayed **21.73 Free-form**. Per question type: how9.3023, other7.1429, what17.3077, when0, where55.5012, why0 and yes/no89.6640. Image-clustered95% CI **[54.17,57.08]**. Timing: TTFT mean0.048381s (p500.047642, p950.051076), TPOT0.020096s/token (**49.76 tokens/s**), request latency mean0.099247s (p500.086741, p950.149540).
- Same-seed, same-split/epoch3 descriptive comparisons: versus Static P20 **54.8650**, V0 is **+0.7829 Overall** with about46.0x its trainable parameters; versus CoCoOp-style P20/H160 **57.4053**, **-1.7574** with about2.70x its parameters; versus Full-Attention LoRA-r8 **59.3386**, **-3.6907**; versus final Dense Sandwich QDPT **60.7765**, **-5.1286** while using about30.19% as many trainable parameters. No paired significance test has been calculated for these comparisons; overlapping standalone CIs are not a paired test. One seed cannot establish stability.
- Diagnostic files expected at the output root are `v0_first_batch_audit.json`, `v0_diagnostics.jsonl`, `train_report.json` and `preflight_tests.log`; their exact offset/question RMS, branch gradient, map entropy/layer-weight trajectories, loss and training-time values were not supplied in this report and remain pending extraction. Thus the completed evaluation establishes that V0 is trainable and beats Static P20 modestly, but does **not** yet establish a competitive parameter-performance advantage over the stronger lightweight CoCoOp-style control, nor explain the deficit's mechanism.
- Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_offset/pathvqa_v0_visual_selection_offset_seed44_20260923`; checkpoint `checkpoints/epoch_3`; predictions and summary under `eval_validation/epoch_3`; selected score in `selected_result.tsv`.

### 2026-09-23 - V0 seed44 diagnostic supplement supplied by user

- Supplements the completed `pathvqa_v0_visual_selection_offset_seed44` run above; same PathVQA Validation, seed44/data seed42, configuration and output root. No new training or evaluation was performed in this task. Overall remains55.6479, Yes/No89.6640, displayed Free-form21.73. Source is the user's pasted audit/trajectory extraction; raw server JSON files were not independently fetched. This supersedes the preceding statement that these diagnostic values had not been supplied, without changing the historical record.
- Parameter audit confirms2,356,675 total: p20 51,200; visual_s8 8,192; visual_av10 10,240; question_context 345,088; maps448,896; layer_condition507,267; offset985,792. Preflight: Visual18 Normal(0,0.02), measured S8/Av10 std0.01988239/0.02008527, orderS8_then_Av10 at code layer17; output Normal(0,1e-4), measured std0.00009989, zero bias.
- Training completed3 epochs in6,164.6126s (about1.7124h),9.565 reported samples/s,0.299 steps/s, train_loss12.686219504338293. This is not a matched throughput comparison to the historical controlled LoRA/QDPT benchmark. Trajectory extraction contains93 diagnostic records.
- First real-batch forward: question_rms0.01982339, condition_rms0.19342539, down_rms0.01612866, native_value_rms0.72621554, offset_rms0.0001746317, offset/question0.00880937,16 question tokens. Layer5/11/17 map normalized entropy0.9998763/0.9999024/0.9999017; top mass0.00499862/0.00505552/0.00479446; layer weights0.2854624/0.3653794/0.3491583; summary RMS0.4780350/0.4780597/0.4780256. Similar RMS does not establish identical summary directions.
- First-batch gradient-group norms: p20 13.41945, S8 0.1531375, Av10 0.1548467, question_context0.002940716, maps0.000687902, layer_condition0.1954740, offset24.147509. Query/key/value-condition projection weight gradients are nonzero: layers5/11/17 query0.0001497562/0.00008223893/0.00005531780, key0.0005553048/0.0002663352/0.0002047185, value_blocks0.1098669/0.1324970/0.09251325. These value_blocks are condition projections, not evidence of a newly trained full CA Value path. First-batch audit versus trajectory gradient aggregation/clipping conventions were not verified; do not directly compare their norm magnitudes as identical measurements.
- Last10-record means: offset/question0.681297, condition_rms0.594963, down_rms0.037482, offset_rms0.0143537. Final record respectively0.56328/0.633216/0.0370365/0.0116841. Ratio of reported mean condition RMS to mean down RMS is about15.87; it is not a measured per-token ratio distribution.
- Layer5/11/17 last10 mean map entropies0.980851/0.907977/0.811040; final0.991176/0.917226/0.725843. Last10 mean top masses0.00961219/0.020403/0.061650; final0.0114216/0.0193202/0.10642. Last10 mean layer weights0.167730/0.549122/0.283148; final0.167234/0.549926/0.282840. Maps became nonuniform, especially layer17, but these values do not prove question dependence or correct localization; weight magnitudes alone do not establish causal layer importance.
- Last10 mean gradient norms: p20 0.00878564, S8 0.00388075, Av10 0.00625056, question_context0.0130757, maps0.0311971, layer_condition0.317571, offset0.944007. Final respectively0.00916384/0.00338909/0.00416129/0.0138296/0.0230235/0.299718/0.953591. The supplied statistics show active finite branches, not numerical divergence; no new implementation audit was performed.
- Diagnostic hypothesis, not a causal conclusion: in delta_i=ReLU(t_i+c+b1)W_up+b2, much larger c than t_i may make activation patterns similar across question tokens, so the visual effect behaves mainly as a shared additive offset rather than token-specific conditional rewriting. Need within-question activation/offset direction measurements and paired inference interventions to distinguish this from useful conditioning, excessive overall offset, or other bottlenecks. RMS0.68 alone is not proof that question semantics were damaged. No rescue training has been selected or authorized.

### 2026-09-23 - PathVQA V0 seed44 epoch3 read-only diagnostic first launch (import failure)

- Exact target: `pathvqa_v0_seed44_epoch3_diagnostic`; implementation revisions `97b3959` and `59c2fd1`. Dataset was intended to be complete PathVQA Validation with the existing V0 model seed44/data seed42, fixed epoch3 checkpoint, original generation protocol and original baseline predictions. Controlled change was read-only forward instrumentation plus planned `offset_off` and `condition_off` inference interventions; **no training, checkpoint edits, Test or other seed**.
- Actual result: script stopped at import time with `ModuleNotFoundError: No module named 'train.data_pipeline'; 'train' is not a package`. **No model or data were loaded, no forward probe or Validation intervention ran, and no Overall/Yes-No/Free-form/where score or paired CI exists for this attempt.** The three subsequent `QWen3WithMMRL.forward` docstring messages are not the Python exception that stopped the run.
- Diagnostic cause: the script used `from train.data_pipeline import build_target_supervision_masks`, whereas the repository's `pathvqa.data_pipeline` exposes that function after adding its `train/` directory to the import path. Corrected the import without changing any V0 model parameters or inference formula. The launcher now prints its chosen output path before running the script.
- Output: the failed launcher created a fresh directory under `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_offset/diagnostics/` containing `diagnostic.log`; its exact dated/suffixed directory name was **not printed by that launcher version** and is pending user confirmation. The original V0 output remains `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_offset/pathvqa_v0_visual_selection_offset_seed44_20260923` and is unchanged. This is an infrastructure/code-entry failure, not evidence for or against V0's mechanism.

### 2026-09-23 - PathVQA V0 seed44 epoch3 read-only diagnostic stopped by train/prefill mask mismatch

- Exact target: `pathvqa_v0_seed44_epoch3_diagnostic`; import-fix revision `b453724`. The intended scope remained the existing V0 model seed44/data seed42 epoch3 checkpoint, deterministic 128-sample Validation forward probe, followed only if the implementation audit passed by full-Validation `offset_off` and `condition_off` inference interventions. No training, checkpoint modification, Test evaluation or other seed was authorized or performed.
- The audit loaded the frozen base and V0 checkpoint successfully and re-confirmed the exact **2,356,675** trainable-tensor checkpoint contract, then stopped on the first audited mismatch at `pathvqa:validation:756`: training real-question IDs were `[12555,1558,419,2168,1473,30]`, while prefill IDs were `[12555,1558,419,2168,1473]`. Token ID30 is the final question-mark token in this case. The predeclared fail-fast condition therefore worked: **no 128-sample statistics and neither complete Validation intervention ran**, so there are no new Overall, Yes/No, Free-form, where, paired-exclusive counts or confidence intervals.
- Cause is in the existing inference fallback of `locate_question_mask`: when raw-question IDs do not exactly match the question followed by the evaluation instruction, it retains only prompt tokens whose complete character offset lies within the raw question. A boundary token spanning the question/newline boundary can therefore be dropped. Training uses the answer-bearing template and exact raw-question span, so the final punctuation is retained. This is a confirmed train/prefill conditioning-mask inconsistency, not evidence for the hypothesized common-offset degeneration.
- Consequence boundary: the image and complete textual prompt still enter the frozen base model; the mismatch specifically changes V0's question-conditioned summary/maps and which real-question embeddings receive the learned offset. The epoch3 checkpoint is not shown to be corrupt, but the reported55.6479 baseline was evaluated with the old inference-mask behavior and is now marked as that historical implementation result rather than a clean evaluation of the intended train/prefill-identical formula. The frequency and score effect are unknown because the audit correctly stopped at the first mismatch.
- Decision: stop this diagnostic route at the implementation audit as preregistered. Do not interpret `offset_off`/`condition_off`, do not choose Norm/gate/LR changes, and do not retrain yet. The smallest justified follow-up, only after separate authorization, is to repair the inference boundary alignment and rerun the **normal** epoch3 Validation baseline with the same checkpoint before deciding whether the two interventions or any retraining remain meaningful.
- Exact output: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_offset/diagnostics/pathvqa_v0_seed44_epoch3_diagnostic_20260923_1`; `diagnostic.log` contains the fail-fast traceback. Original checkpoint and predictions were not overwritten.
- Follow-up implementation (not an experiment result): the inference fallback now assigns every tokenizer token overlapping the raw-question character interval to the question, including a final token that also spans the following newline, and then requires the resulting token-ID sequence to equal the standalone training question IDs exactly. A new target, `pathvqa_v0_seed44_mask_fixed_validation`, is limited to the corrected **normal** full Validation pass with the same checkpoint and a paired comparison against the historical predictions. Its score is pending; no intervention or retraining is implied by this code change.

### 2026-09-23 - PathVQA V0 seed44 mask-fix v1 normal Validation stopped during warmup

- Exact target: `pathvqa_v0_seed44_mask_fixed_validation`; mask-fix v1 revision `ef1a0f5`. Intended dataset/protocol was complete PathVQA Validation using the unchanged V0 seed44/data seed42 epoch3 checkpoint and original generation settings, followed by a paired comparison with the historical55.6479 predictions. No training, checkpoint edit, Test, other seed, `offset_off` or `condition_off` was run.
- Actual result: the model and checkpoint loaded and the2,356,675 parameter contract passed, but the evaluation stopped in the timing warmup before any scored prediction. For the warmup question, standalone/training IDs ended in token30 while the complete prefill prompt represented the final question mark plus following newline as token5267: training `[12555,614,5558,862,96092,30]`, prefill-overlap `[12555,614,5558,862,96092,5267]`. Therefore **no Overall, Yes/No, Free-form, where, paired-exclusive counts or CI exists** for v1.
- Diagnosis: v1 correctly restored the missing boundary position but made an invalid stronger assumption that contextual tokenization inside `question + newline + instruction` must preserve the standalone final token ID. It need not; position alignment and conditioning-source identity are separate concerns. This failure is from the repair guard, not from the checkpoint or the common-offset hypothesis.
- Corrective implementation (not yet a result): v2 supplies the conditional branch with separately tokenized raw-question IDs, exactly matching training semantics, while using the overlapping full-prefill positions only as delta write targets. Source and target token counts must match one-to-one; otherwise inference fails. The complete text prompt, frozen base path and decoding protocol are unchanged. The next authorized run remains only the corrected normal Validation baseline.
- Output root is expected from this target's first allocation at `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_offset/diagnostics/pathvqa_v0_seed44_mask_fixed_validation_20260923`; the user-supplied excerpt omitted the launcher's output-path line. `mask_fixed_validation.log` contains the traceback. If the launcher printed a suffix, append a correction rather than replacing this record.

### 2026-09-23 - V0 seed44 mask-fix v2 normal Validation completed

- Target: `pathvqa_v0_seed44_mask_fixed_validation`; exact mask policy `standalone_training_source_with_prefill_overlap_targets_v2`. Same original V0 seed44/data seed42 epoch3 checkpoint, PathVQA Validation6,259 questions/832 image clusters, original generation protocol. Only normal inference after boundary/source-mask correction; no retraining, checkpoint changes, Test, other seed or offset/condition-off intervention. Source: user-supplied evaluation and paired JSON; raw server artifacts not independently fetched in this task; exact executing commit not supplied.
- Overall **56.7503**, Yes/No **89.5040**, Free-form **24.0906**. Types: how7.7519, other7.1429, what19.6625, when0, where59.4132, why0, yes/no89.5040. Standalone image-clustered95% CI[55.2321,58.2468],2,000 iterations,bootstrap seed42. Trainable parameters unchanged2,356,675.
- Paired against historical old-mask55.647867: Overall **+1.1024125**, variant-only/baseline-only correct202/133 (net69), exact McNemar p=0.0001935816, image-clustered paired95% delta CI[+0.4775435,+1.7332598],10,000 iterations,seed42. Free-form **+2.3611997**,164/90,p=3.9998786e-6; Yes/No **-0.1600**,38/43,p=0.6569925. What **+2.3547881**,130/70,p=2.6528756e-5; where **+3.9119804**,34/18,p=0.0364834 (unadjusted subgroup test); how-1.5503876,0/2,p=0.5; other/when/why unchanged.
- Correction: use56.7503 as the current normal V0 evaluation under the repaired policy; retain55.6479 as historical old-mask result. Descriptively, updated V0 is+1.8853 over Static P20 seed44 54.8650 and-0.6550 below CoCoOp-style seed44 57.4053. These baseline comparisons have no new paired tests. Improvement establishes a material inference-interface effect, not proof of correct visual localization, successful token-specific conditioning or multi-seed stability. The public-offset hypothesis remains untested. Source/target count equality alone is not proof of every contextual token's semantic alignment; v2 intentionally separates standalone conditioning source from prefill overlap write targets.
- Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_offset/diagnostics/pathvqa_v0_seed44_mask_fixed_validation_20260923_1`. This completes v2 and supersedes preceding pending-score status. Timing and forward diagnostics were not included in this result excerpt.
- Diagnostic continuation authorized after this completion: retain the exact v2 mask/source policy and use `mask_fixed_normal` under this output root as the paired normal baseline. The 128-question probe and two interventions are pending server execution; no normal baseline rerun or rescue training is scheduled. Original training-audit files are read from the original checkpoint's training root, not from the repaired evaluation directory.

### 2026-09-23 - V0 seed44 repaired-mask offset_off and condition_off Validation interventions

- User supplied completed results for variants `offset_off` and `condition_off` of the planned `pathvqa_v0_seed44_epoch3_diagnostic` continuation. Existing V0 seed44/data seed42 epoch3 checkpoint, full PathVQA Validation6,259 questions, repaired v2 mask/source protocol; no retraining, Test or other seed. Normal paired reference is56.7503/89.5040/24.0906/59.4132 (Overall/Yes-No/Free-form/where), from `pathvqa/outputs/visual_selection_offset/diagnostics/pathvqa_v0_seed44_mask_fixed_validation_20260923_1`. Exact intervention output directory, executing commit, raw reports, CI resampling settings and128-sample probe statistics were not included in the user's excerpt and remain pending; do not assume intervention files reside in the normal-baseline directory. Scores below are copied from the user, not independently recomputed.
- `offset_off`: only final question residual delta disabled. Overall49.2251, delta-7.5252, variant-only/normal-only correct143/614, paired95% delta CI[-8.4364,-6.5907]; Yes-No84.6080, delta-4.8960,70/223,CI[-5.9360,-3.8952]; Free-form13.9438, delta-10.1468,73/391,CI[-11.6815,-8.6246]; where37.8973, delta-21.5159,11/99,CI[-26.1614,-17.0732]. Remaining parameters retained.
- `condition_off`: only visual condition c at the offset MLP addition disabled; trained text offset path retained. Overall51.9412, delta-4.8091,123/424,CI[-5.5663,-4.0373]; Yes-No86.6560, delta-2.8480,63/152,CI[-3.7544,-1.9500]; Free-form17.3261, delta-6.7645,60/272,CI[-8.0287,-5.5752]; where42.7873, delta-16.6259,6/74,CI[-20.6825,-12.7139].
- Both interventions substantially damage the existing model, especially open/spatial questions. The current checkpoint depends on both the offset path and its visual condition; zeroing the condition is not a rescue. This does not measure retrained standalone component contributions, prove sample-specific visual grounding or exclude harmful common-offset behavior. Zeroing c changes the ReLU regime and inference distribution; a shared learned bias can also be important. The2.7161-point difference between intervention scores is descriptive, not an additive decomposition of text/vision contributions. No normalization, LR, width, retraining or further inference sweep selected from these results. Await existing128-sample probe output before choosing one rescue hypothesis.

### 2026-09-24 - V1 seed44 first training launch stopped at optimizer step 49

- Exact experiment/target: `pathvqa_v1_visual_selection_prefix_p20_seed44`, executing implementation commit `807cc9b`; PathVQA train, model seed44/data seed42, intended 3 epochs and fixed epoch3 Validation. Controlled V1 change relative to V0: preserve three-layer question-guided visual selection, common native Value and Visual18; replace question-token residual with one shared conditional shift on existing P20. Expected/audited trainable count: 1,864,963. Source: user-supplied server traceback and diagnostics; this run did not reach a checkpoint or Validation, so Overall, Yes/No, Free-form and per-type scores are **not available**. Test/other seeds were not run.
- Progress/failure: at displayed `49/1845` optimizer steps after about 4m49s, `condition_p20` raised `RuntimeError: V1 shared shift exceeds bf16 tolerance: 0.01171875`. The first real-batch audit had passed. Available step40 diagnostics: finite gradients for all seven groups; `condition_rms=0.25596842`, `offset_rms=0.00543662`, `p20_rms=0.63685185`, `offset_to_p20_rms=0.00853672`; normalized map entropies for layers5/11/17 were `0.99983507/0.99989104/0.99987507` approximately. The launcher then reported one failed experiment.
- Cause/correction: the code broadcasts one identical float shift to all20 P20 positions, but the guard recovered an "effective delta" by subtracting distinct **BF16-rounded** base P20 values after addition. As P20 magnitudes grew with LR0.3, position-dependent BF16 rounding produced a spread over the arbitrary0.01 threshold. This is a false-positive monitoring assertion; it does not establish an architecture failure or a change in the intended shared-shift formula. Follow-up code removes only the invalid numeric gate, retains finite/shape and native-embedding checks, and logs the BF16 effective-delta spread as a descriptive diagnostic. Forward computation, optimizer and schedule are unchanged. No intermediate checkpoint exists (`save_strategy=no`), so a rerun must start from step0.
- Output path (confirmed from the user's `[PATHVQA_V1_CONFIG]` line): `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_seed44_20260924`; `train.log` and `v1_real_batch_preflight.json` are the expected partial artifacts. Do not treat this partial run as a scored V1 result.

### 2026-09-24 - V1 conditional prefix P20 seed44 completed (accumulation normalization deviation)

- Exact experiment: `pathvqa_v1_visual_selection_prefix_p20_seed44`; PathVQA, model seed44/data seed42, 3 epochs, fixed epoch3 complete Validation (6,259 questions, 832 image clusters); no Test or other seeds. Controlled change from V0: retain question-guided layer5/11/17 selection, common native Value, condition aggregation and Visual18; replace real-question offsets with one shared Linear(192,2560)(ReLU(c)) shift on existing P20 before full chat. Trainable parameters 1,864,963. Plan records running commit `4636416ee99768c667377f0c66b5809daf48ffcd`; final evaluation commit not independently verified. Source: user-supplied completion/paired output, not independently retrieved server artifacts.
- Overall **57.5491**; Yes/No **89.4080**; Free-form **25.78** (reported rounded). Types: how9.3023, other7.1429, what21.0754, when0, where62.8362, why4.7619, yes/no89.4080. Image-clustered95% CI [56.03,58.96],832 clusters; standalone bootstrap settings not supplied.
- Paired Overall, variant-only/baseline-only correct: repaired V0 56.7503 ->57.5491, delta+0.7988,316/266,95% clustered delta CI[-0.06516091499313523,1.6414386027537595]; CoCoOp-style seed44 57.4053 ->57.5491,delta+0.1438,318/309,CI[-0.6943600578013559,0.9793063377950703]; Static P20 seed44 54.8650 ->57.5491,delta+2.6841,422/254,CI[1.7787777063745518,3.572553099204359]. Each paired bootstrap uses10,000 iterations,seed42,832 image clusters. No paired subgroup CIs supplied.
- Timing: TTFT count6259,mean0.083398,p500.083064,p950.087939,min0.061458,max0.38804 seconds; TPOT0.035026 seconds/token,28.55 tokens/sec; request mean0.166382,p500.141294,p950.253236,min0.102527,max0.696552 seconds. Final training runtime/peak memory/final diagnostics not supplied. Historical timing comparisons are not controlled hardware/runtime benchmarks.
- Protocol deviation, reported by user: Transformers5.0.0/Accelerate1.12.0; direct real-batch forward loss3.8914. Wrapper forward(**kwargs) causes Trainer model_accepts_loss_kwargs=True, but backbone loss ignores window num_items_in_batch; Trainer skips division by16 and Accelerate accumulation is1. Logged loss is approximately a sum of16 microbatch means; pre-clipping gradients are approximately16x the equal-microbatch mean gradient. Post-clipping group norms versus pre-clipping Trainer grad_norm explain their different scales. AdamW/clipping preclude claiming16x parameter updates. This run completed unchanged and must retain this deviation label. Same-logits manual CE and independent full/partial accumulation-window numerical checks remain pending; historical baseline runtime/version applicability is unknown.
- Interpretation: positive single-seed gain over Static with paired CI excluding0; positive point estimate versus V0 but CI includes0; no established gain or equivalence versus CoCoOp. Where rises3.4230 versus repaired V0 and5.1345 versus CoCoOp, descriptive only and not proof of localization. V1 uses about2.14x CoCoOp parameters and about20.86% fewer than V0. No stability conclusion or clean injection-location causal attribution (output head also changed). Retain checkpoint; complete normalization and historical-protocol audit before selecting corrected retraining.
- Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_seed44_20260924_1`; checkpoint `checkpoints/epoch_3`; predictions `eval_validation/epoch_3/pathvqa_predictions.json`; summary `eval_validation/epoch_3/pathvqa_summary.json`.

### 2026-09-24 - V1 seed44 epoch3 loss/gradient accumulation read-only numerical audit

- Exact diagnostic target: `pathvqa_v1_loss_scaling_audit`; implementation commit `e42ae46`, executing Git hash is recorded by `v1_loss_scaling_audit.json` but was not present in the user-pasted terminal excerpt. Dataset: PathVQA train19,654, data seed42, model seed44, fixed completed V1 epoch3 checkpoint from `pathvqa_v1_visual_selection_prefix_p20_seed44_20260924_1` (training commit `4636416ee99768c667377f0c66b5809daf48ffcd`). Controlled diagnostic change: at fixed parameters, compare hand-scaled equal-microbatch CE gradient, original `V1Trainer.training_step` and the candidate with only `trainer.model_accepts_loss_kwargs=False`; no optimizer/scheduler step, parameter update, real clipping, retraining, Validation or Test. Thus **no new Overall/Yes-No/Free-form scores**; the existing V1 Validation **57.5491/89.4080/25.78** remains unchanged and retains its normalization-deviation label. Independent output: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/diagnostics/pathvqa_v1_loss_scaling_audit_20260924` (`v1_loss_scaling_audit.json`, `audit_summary.md`, adjacent launcher log).
- Same-logits causal CE: after P20 insertion,12 effective target tokens, FP32 shifted CE sum20.23833656 and mean **1.6865280867**; direct `outputs.loss` **1.6865280867**, absolute/relative error **0**. This is the trained epoch3 checkpoint, not the initial real-batch preflight loss3.89144063. Supplying full-window `num_items_in_batch=228` to the model leaves the loss exactly1.6865280867 (difference0), confirming that the count does not enter the V1 backbone loss denominator. Supervised examples decode to newline + `an abnormal tripolar spindle` / `no` + chat end/newline, consistent with answer supervision rather than P20 targets; the first20 expanded labels are all `-100`.
- Prepared Trainer DataLoader used batch2 on19,654 rows, giving9,827 microbatches and an actual **3-microbatch tail window**. The audited sampler order is a fresh equivalent sampler, not a replay of the historical epoch3 RNG order. Full16-window input has228 nonignored labels; tail3 has50. Trainer passes `num_items_in_batch=228/50` on the original path and none on the candidate path. Original loss is returned un-divided, candidate `training_step` returns each microbatch loss divided by the actual window size16/3.
- Full K16, **overall preclip**: hand reference norm0.96141398, original Trainer15.37775517 (**15.9949361×**, cosine0.9999924, relative L2 error14.99498), corrected candidate0.96152389 (**1.0001143×**, cosine approximately1, relative L2 error0.0054861). All seven trainable groups show original/reference norm ratios approximately15.99–16.03 and corrected/reference ratios approximately1.0001–1.0026. Candidate passes the preregistered numeric check.
- Tail K3, **overall preclip**: hand reference norm1.78812253, original Trainer5.36089230 (**2.9980564×**, cosine0.9997904, relative L2 error1.99844), corrected candidate1.78791976 (**0.9998866×**, cosine approximately1, relative L2 error0.0079305). Group ratios vary modestly with BF16 accumulation (original about2.959–3.065; corrected about0.989–1.0013), but the overall result confirms division by the actual3 rather than a fixed16. Both window checks report `true`; matched RNG and zeroed gradients were used for each path. Cosines slightly above1 in a few float reductions are numerical roundoff, not stronger-than-perfect alignment.
- Threshold1 global clipping on **gradient copies**: K16 hand reference0.961414, original1.000001, candidate0.961524; K3 hand/reference and both compared copies are approximately1.0. Clipping thus removes most of the original norm inflation and prevents interpreting preclip16×/3× as corresponding parameter-update multipliers; it does not undo the protocol deviation, especially for windows/groups below clipping and optimizer dynamics. No actual diagnostic gradient was clipped or applied. The script passed its parameter SHA256 before/after check and exited `[DONE]`.
- Audit interpretation: **forward token-mean CE is correct; the original Trainer/Accelerate accumulation path is wrong for the intended equal-microbatch mean because the model ignores `num_items_in_batch`; setting only `model_accepts_loss_kwargs=False` numerically matches that intended objective for K16 and K3.** Do not additionally divide loss or alter Accelerate accumulation; do not silently reinterpret the target as whole-window token-weighted CE. This confirms the V1 gradient-scaling defect, not that the existing Validation score should be arithmetically corrected or that all earlier methods share it. The user excerpt omits the JSON's exact runtime package versions, source locations, parameter hashes, and five-method historical provenance table; previously reported server versions are Torch2.8.0+cu128, Transformers5.0.0, Accelerate1.12.0, but full audit evidence and historical classifications remain pending extraction. The independently guarded corrected-training entry exists but was **not** run; any matched seed44 corrected rerun requires separate authorization.
- Supplement from the user-provided `audit_summary.md`: executing audit commit is **`e42ae4608bcbb93137b3c9e410a565f03800237e`**, and runtime is explicitly **PyTorch2.8.0+cu128 / Transformers5.0.0 / Accelerate1.12.0**. Trainer `model_accepts_loss_kwargs=True`, Trainer accumulation16, Accelerate accumulation1; installed loop clips before `on_pre_optimizer_step` and calls optimizer afterward, while this audit intercepted before clipping. The summary confirms no optimizer/scheduler step or checkpoint write. This corrects the preceding 'runtime package versions omitted' status without altering any result.
- The summary's historical seed44 provenance table gives **unknown run commit and unknown recorded runtime versions for all five**: V0 `pathvqa_v0_visual_selection_offset_seed44_20260923`, CoCoOp `pathvqa_cocoop_style_p20_h160_seed44_20260909`, Static P20 `pathvqa_prompt_tuning_len20_seed44_20260827`, final QDPT Sandwich `pathvqa_qdpt_d768_question_q10_l17_p20_s8_av10_sandwich_seed44_20260909`, and LoRA-r8 `pathvqa_lora_full_model_attention_r8_seed44_20260830`. Their loss-kwargs support, `num_items_in_batch` denominator path, and Trainer/Accelerate normalization during those historical runs remain **evidence insufficient**, not confirmed affected or unaffected. The table's repeated 'PEFT wrapper or source unavailable' phrase is a fallback for unavailable training-commit source, **not** evidence that the four Prompt-family wrappers use PEFT; current checkout has `forward(**kwargs)` wrappers for V0/CoCoOp/Static/QDPT, while LoRA is separately wrapped by PEFT. Current source similarity cannot retrospectively establish old runtime versions or exact loss protocols. No historical score is modified.

### 2026-09-24 - V1 normalization-fixed seed44 epoch3 Validation completed

- Exact experiment: `pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed44`; PathVQA model seed44/data seed42, authorized from-scratch matched 3-epoch run, fixed epoch3 complete Validation6,259 questions/832 image clusters. Sole intended training change from prior V1: `trainer.model_accepts_loss_kwargs=False`, restoring equal-microbatch mean accumulation using actual full/tail window sizes. V1 architecture/initialization/LR groups/optimizer/clipping/schedule unchanged; configured trainable count1,864,963. Source: user-supplied evaluation output; executing commit, final train report, runtime/version attestation and final diagnostics not supplied in this excerpt. No new Test/other-seed result reported.
- Overall **58.57** (rounded terminal value; exact unrounded summary pending); Yes/No **90.2080** (headline90.21); Free-form **27.03** (rounded). Types: how9.3023, other7.1429, what21.9780, when0, where66.7482, why4.7619, yes/no90.2080. Image-clustered95% CI[57.07,60.05],832 clusters; standalone resampling settings not supplied.
- Descriptive changes versus original V1 normalization-deviation result57.5491/89.4080/25.78/62.8362: Overall approximately+1.02, Yes-No+0.8000, Free-form approximately+1.25, where+3.9120 percentage points. Versus repaired V0 Overall56.7503, approximately+1.82; versus CoCoOp57.4053, approximately+1.16; versus Static54.8650, approximately+3.71. No paired comparison output was supplied for this new run; do not reuse old V1 paired CIs or infer significance from standalone CIs. Historical baseline normalization protocols remain unknown.
- Timing seconds: TTFT count6259,mean0.084144,p500.083734,p950.090617,min0.061189,max0.487069; TPOT0.035596 seconds/token,28.093 tokens/sec; request count6259,mean0.169154,p500.144761,p950.256724,min0.102099,max0.746797. Train runtime/peak GPU memory/final loss and gradient/map diagnostics pending.
- Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed44_20260924`; predictions `eval_validation/epoch_3/pathvqa_predictions.json`; summary `eval_validation/epoch_3/pathvqa_summary.json`; planned checkpoint `checkpoints/epoch_3` (checkpoint line not included in this excerpt).
- Interpretation: corrected normalization gives a higher point estimate in the matched seed44 experiment, with improvements in both answer types and where; now use this explicitly named corrected run as the current V1 exploration reference. Keep old57.5491 and all historical results unchanged. One seed does not establish stability, paired significance, or a general normalization-fix benefit for other architectures. Next step is extract exact summary, paired prediction comparisons and final train metadata from existing artifacts; no new training or Test scheduled.

### 2026-09-25 - V1 normalization-fixed read-only diagnostic preflight failure

- Exact target: `pathvqa_v1_norm_fixed_seed44_diagnostic` on PathVQA Validation, model seed44/data seed42, fixed `pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed44_20260924/checkpoints/epoch_3`; diagnostic implementation commit `7c0e80c`. Controlled operations: read-only paired comparisons, fixed 128-question forward probe, and a small intervention preflight. No training, parameter update, Test, other seed, or full Validation intervention was completed. Therefore this run has **no new Overall/Yes-No/Free-form intervention score**; the existing corrected V1 reference remains approximately **58.57/90.2080/27.03** pending exact summary extraction.
- User-supplied traceback: during the uniform-map preflight, `diagnose_pathvqa_v1_norm_fixed.py:495` attempted `p["grid"]` and raised `KeyError: 'grid'`. The V1 hook wrote `grid` only when `diagnostic_capture_features=True`, whereas preflight used `diagnostic_probe={}` without feature capture. This is missing diagnostic metadata, not evidence that the map, checkpoint, or model forward failed. The Transformers warning that `temperature/top_p/top_k` generation flags may be ignored is separate and is not the traceback cause.
- Earlier same-run artifacts may include `normal_verified.json`, `paired_baselines.json`, `condition_question_pairs.json`, and `probe_128.json`, but their contents were not supplied and must not be interpreted yet. The exact automatically allocated output directory was not included in the supplied traceback; expected location is under `pathvqa/outputs/visual_selection_prefix/diagnostics/pathvqa_v1_norm_fixed_seed44_diagnostic_*`. Fix: always record current `grid` whenever a diagnostic probe is active, while copying full visual features only for the explicit capture probe. Rerun the same read-only target in a new directory; the small-sample gate remains mandatory.

### 2026-09-25 - Normalized V1 seed44 paired comparison and checkpoint interventions completed

- Exact diagnostic target: `pathvqa_v1_norm_fixed_seed44_diagnostic`; PathVQA complete Validation6259 questions/832 image clusters, fixed normalized V1 seed44/data seed42 epoch3 checkpoint. Source: user-pasted completed report.md; raw JSON, final executing commit and detailed preflight outputs not independently retrieved. No training, parameter updates, Test or new model seeds. This completes the retry after the historical grid-metadata preflight failure; preserve that failed-run entry.
- Normal reference exact extracted scores: **58.5717 Overall /90.2080 Yes-No /27.0262 Free-form**, what21.9780,where66.7482. This supplements earlier rounded58.57/27.03 without changing the checkpoint.
- Paired baselines (V1 minus comparator), image-cluster bootstrap10000,seed42: original V1 delta+1.0225,95%CI[+0.2861,+1.7806],V1-only280/comparator-only216; repaired V0 +1.8214,CI[+0.9927,+2.6473],355/241; CoCoOp +1.1663,CI[+0.4047,+1.9510],325/252; Static P20 +3.7067,CI[+2.7645,+4.6560],468/236. Deltas copied as reported (computed from unrounded scores), not recomputed from rounded endpoints. All four intervals exclude0; inference is conditional on these fixed checkpoints and evaluation sampling, not seed robustness or isolation of architecture from differing historical protocols. Historical comparator normalization protocols remain unverified.
- Full Validation interventions versus normal: same_type condition-question mismatch **55.6958**,delta-2.8759,95%pairedCI[-3.4472,-2.2992],normalized prediction changed fraction0.1396; cross_type **51.8933**,delta-6.6784,CI[-7.4929,-5.8937],changed0.2315; uniform_map **57.3574**,delta-1.2143,CI[-1.7321,-0.7077],changed0.1294. Intervention Yes-No/Free-form/what/where, discordant correct counts and full mismatch coverage were not included in the report excerpt and remain pending; do not infer them from totals. Conditions modify only the conditional path as designed; raw audit checks not independently inspected this turn.
- Forward probe: fixed128 IDs, same-image Q-swap128/128 coverage, same-Q condition-image swap99/128. report.md points to probe_128.json for map/summary/offset distributions and zero-norm counts but provides none of those values; therefore layer redundancy, condition-image sensitivity magnitude and information loss in aggregation remain unassessed. Question mismatch uses question-text-only types, not reference-answer-derived evaluation types. Disagreement images exported; unreviewed examples remain uncertain.
- Interpretation: both same-type and cross-type mismatches damage this checkpoint, supporting question-content sensitivity beyond the coarse question-type partition; larger cross-type loss is not an additive decomposition of type and semantic effects. Uniform pooling hurts, supporting dependence on learned nonuniform spatial selection, not correct localization or necessity of all three layers. Do not treat uniform-map score57.3574 being near historical CoCoOp57.4053 as equivalence or as a controlled architectural comparison. Next useful reading is subgroup intervention statistics and probe_128.json; no new training authorized by receipt of this report.
- Exact output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/diagnostics/pathvqa_v1_norm_fixed_seed44_diagnostic_20260925_1`; report.md and probe_128.json. Other machine-readable artifact filenames/contents to verify on extraction.

### 2026-09-25 - Existing V1 diagnostic artifacts: subgroup, probe, and exported-image review

- Read-only follow-up of the **same completed** `pathvqa_v1_norm_fixed_seed44_diagnostic` (PathVQA Validation, model seed44/data seed42, epoch3 normalized V1 checkpoint), not a new run. Independently read existing `interventions.json`, `condition_question_pairs.json`, `probe_128.json`, `disagreements.json`, and all 60 already-exported disagreement JPGs from `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/diagnostics/pathvqa_v1_norm_fixed_seed44_diagnostic_20260925_1` after a read-only transfer. No forward, generation, training, checkpoint write, Test, or other seed. Overall reference and interventions remain 58.5717 normal; 55.6958 same-type mismatch; 51.8933 cross-type mismatch; 57.3574 uniform map. The following are **exploratory subgroups**. Accuracy and CI units are percentage points. CI is paired image-cluster bootstrap, 10,000 resamples, seed42; `I-only/N-only` means intervention-only / normal-only correct.

| Intervention | Group (questions/images) | Normal | Intervention | Delta | I-only/N-only | Paired 95% delta CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Same-type Q mismatch | Yes/No (3125/810) | 90.2080 | 88.9600 | -1.2480 | 32/71 | [-1.8477,-0.6581] |
| Same-type Q mismatch | Free-form (3134/821) | 27.0262 | 22.5271 | -4.4990 | 50/191 | [-5.4685,-3.5334] |
| Same-type Q mismatch | what (2548/817) | 21.9780 | 17.5039 | -4.4741 | 38/152 | [-5.4667,-3.4651] |
| Same-type Q mismatch | where (409/408) | 66.7482 | 60.1467 | -6.6015 | 12/39 | [-10.0244,-3.1863] |
| Cross-type Q mismatch | Yes/No (3125/810) | 90.2080 | 87.3920 | -2.8160 | 45/133 | [-3.6141,-2.0249] |
| Cross-type Q mismatch | Free-form (3134/821) | 27.0262 | 16.4965 | -10.5297 | 50/380 | [-11.8933,-9.1783] |
| Cross-type Q mismatch | what (2548/817) | 21.9780 | 14.5604 | -7.4176 | 34/223 | [-8.7042,-6.1782] |
| Cross-type Q mismatch | where (409/408) | 66.7482 | 32.2738 | -34.4743 | 16/157 | [-39.7561,-29.0954] |
| Uniform map | Yes/No (3125/810) | 90.2080 | 89.1520 | -1.0560 | 20/53 | [-1.5894,-0.5311] |
| Uniform map | Free-form (3134/821) | 27.0262 | 25.6541 | -1.3720 | 58/101 | [-2.2538,-0.5091] |
| Uniform map | what (2548/817) | 21.9780 | 21.1146 | -0.8634 | 50/72 | [-1.7728,+0.0390] |
| Uniform map | where (409/408) | 66.7482 | 61.6137 | -5.1345 | 8/29 | [-8.0882,-2.4390] |

- `condition_question_pairs.json` reports **same-type 6259/6259 = 100% actual coverage**, as does cross-type; there are **zero unchanged questions** due to absent donors. Pairing uses question-text-only types rather than reference-answer-derived scoring types. Both mismatch variants retain the LLM-visible original question and image. The cross-type loss, especially exploratory where, does not isolate question type from changed content or prove localization. Uniform-map what CI includes zero; do not claim that particular subgroup has a confirmed loss.
- Fixed128 probe, percentiles below are **p05 / p25 / p50 / p75 / p95**. Layer pairs 5↔11, 5↔17, 11↔17 respectively: common-grid map JS = `0.185/0.239/0.303/0.358/0.443`, `0.223/0.289/0.357/0.422/0.499`, `0.106/0.144/0.221/0.286/0.402`; preprojection common-Value summary cosine = `0.863/0.924/0.951/0.973/0.985`, `0.747/0.876/0.931/0.960/0.983`, `0.851/0.927/0.965/0.983/0.993`; symmetric relative summary L2 = `0.186/0.254/0.343/0.432/0.573`, `0.191/0.309/0.389/0.554/0.817`, `0.139/0.199/0.290/0.430/0.604`. Distinct maps become more similar in common-Value summaries, but summary relative differences are still substantial; high cosine alone does not establish redundancy. 11↔17 is the closest pair by these metrics, not a demonstrated dispensable layer.
- Normal final prefix shift `b(I,Q)`: L2 norm percentiles `31.57/36.25/40.63/44.25/49.42`; shift/P20 RMS ratio `0.292/0.336/0.376/0.410/0.458`. Probe-set shift mean norm31.14; per-example mean-centered shift norm `10.20/17.38/22.50/34.13/40.28`. All128 normal shifts have defined non-near-zero norms. There is a sizable common component but also nontrivial variation; not a collapsed single shift.
- Same-image different-question probe covers128/128: raw offset symmetric relative change percentiles `0.002/0.014/0.189/1.237/1.355`, centered `0.004/0.024/0.400/1.643/1.906`; raw cosine `0.101/0.247/0.990/1.000/1.000`, centered `-0.775/-0.282/0.935/1.000/1.000`. Layer5/11/17 map-JS medians `0.0097/0.0058/0.0100`; summary-relative medians `0.0539/0.0561/0.0589`. Same-question different **condition-image features** covers99/128: raw offset relative `0.065/0.166/0.489/0.843/0.963`, centered `0.140/0.296/0.794/1.493/1.754`; raw cosine `0.537/0.649/0.889/0.988/0.999`, centered `-0.516/-0.077/0.733/0.968/0.995`. Layer map-JS medians `0.265/0.264/0.339`; summary-relative medians `0.831/0.849/0.884`. No undefined/near-zero offset norms in these comparisons. The conditional-image probe leaves the native LLM image unchanged and does not decode answers.
- On the **same 99 image-swap-eligible rows**, question-swap raw relative offset change is `0.005/0.025/0.241/1.259/1.372` and centered `0.004/0.050/0.676/1.681/1.918`; image-swap values are the 99-row series above (raw median0.489, centered median0.794). These are donor-policy-dependent forward sensitivities, not comparable causal effect sizes. The missing29 image swaps arise because the script accepts only a prior *different-image* donor with the exact same `image_grid_thw`, with a maximum16-key feature bank. Among missing rows: yes/no13, what8, where1, how6, when1; five are confirmed initial bank anchors, while the individual reason for the other24 cannot be resolved because per-row grid/bank-state was **not saved**. Do not classify them more finely or silently impute data.
- Reviewed the preselected 15 examples in each of `what_v1_only`, `what_cocoop_only`, `where_v1_only`, `where_cocoop_only` (all60 exported images, no resampling). Visible patterns: many `where` errors are broad organ/organ-system classification rather than within-image spatial relations (e.g. V1-only spleen-vs-GI IDs2826/2758/2592; CoCoOp-only oral-vs-heart/urinary IDs4601/4630, pancreas-vs-oral/urinary IDs5083/5070/5031). Some `what` disagreements are answer-granularity or scoring-language cases: hand/extremities IDs1366/1382, liver/hepatobiliary IDs3273/3578, and `miliary spread`/`miliary` ID5235; ID3299 has reference `this`, V1 `this`, CoCoOp a descriptive lesion answer. Some gross anatomy is recognizable (lung ID5207, foot/skin ID5433), but many histology images require domain expertise and are marked visually uncertain. This audit does **not** establish that learned maps select correct pathological regions or explain every paired score difference.
- Evidence-based decision: keep the question-conditioned prefix path and learned nonuniform maps for now; both have measurable checkpoint dependence. The data do **not** isolate the value of each of the three layers, and 11↔17's partial similarity is insufficient to name a safe layer to delete or a defensible parameter saving. Priority simplification question is whether all three independently learned map heads are necessary, but no specific deletion/retraining is authorized or selected. Historical comparator normalization remains unknown and one seed cannot establish stability.

### 2026-09-25 - Normalized V1 seed45 epoch3 Validation completed

- Exact experiment: `pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed45`; PathVQA model seed45/data seed42, from-scratch3 epochs, fixed epoch3 complete Validation6259/832 images. Authorized controlled variable is model initialization seed44 ->45; corrected accumulation, architecture,1,864,963 trainable parameters and remaining training/evaluation settings intended unchanged. Source: user-supplied terminal results; run commit, runtime environment, final train report and diagnostics not provided here. No Test or other additional seed evaluated.
- Overall **57.17** (rounded; exact summary pending), Yes/No **88.9920**, Free-form **25.43** (rounded). Types: how8.5271,other14.2857,what20.5259,when0,where63.5697,why4.7619,yes/no88.9920. Image-clustered95%CI[55.67,58.58],832 clusters; resampling settings not included.
- Against corrected V1 seed44 58.5717/90.2080/27.0262/66.7482, Overall drops approximately1.40,Yes-No1.2160,Free-form approximately1.60,where3.1785 points. Two-seed Overall mean approximately57.87 and gap1.40; Free-form mean approximately26.23. Use exact seed45 summary before quoting more precision. Original QDPT seeds44/45 mean59.0350,gap3.4830; new gap is smaller but mean is also approximately1.16 lower, so do not claim a no-performance-cost stability fix. New parameter count is about23.89% of old7,805,184 (76.11% reduction). Two seeds do not establish a reliable variance reduction.
- Historical same-seed CoCoOp45 Overall56.3988: V1 approximately+0.77; both observed V1 seeds exceed corresponding historical CoCoOp scores in point estimate. No new paired comparison for seed45 and historical normalization protocols still unverified.
- Timing seconds: TTFT count6259,mean0.049916,p500.049611,p950.053239,min0.029662,max0.48125; TPOT0.016547,60.432 tokens/s; request count6259,mean0.093891,p500.082913,p950.137895,min0.050157,max0.549581. Large speed difference from seed44 (TTFT0.084144,TPOT0.035596) requires checking GPU/runtime/attention backend/generation and timing settings; it is not evidence of a seed-driven speedup or proof of a protocol mismatch. Training time/peak memory pending.
- Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed45_20260925`; predictions `eval_validation/epoch_3/pathvqa_predictions.json`; summary `eval_validation/epoch_3/pathvqa_summary.json`. Keep seed44 unchanged. Reasonable next training candidate is unchanged seed46 to complete a3-seed check, not yet authorized by this result message.

### 2026-09-25 - Normalized V1 seed46 completed and three-seed exploratory summary

- Exact experiment: `pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed46`; PathVQA model seed46/data seed42, intended matched3 epochs and fixed epoch3 complete Validation6259/832 images, corrected accumulation,1,864,963 parameters. Only intended variable versus seeds44/45 is initialization seed. User supplied evaluation output; executing commit, training/runtime attestation and final diagnostics not included. No Test or additional seed.
- Overall **57.58** (rounded, exact summary pending), Yes/No **90.1760**, Free-form **25.08** (rounded). Types: how7.7519,other7.1429,what20.0157,when0,where64.5477,why4.7619,yes/no90.1760. Image-clustered95%CI[56.15,58.99],832 clusters; bootstrap details omitted.
- TTFT seconds count6259,mean0.049875,p500.049747,p950.053006,min0.029815,max0.377339; TPOT0.016247seconds/token,61.548tokens/sec; request mean0.093465,p500.084911,p950.130747,min0.050871,max0.465655. Similar to seed45 timing, still unlike seed44; no controlled speedup claim. Runtime/peak training memory pending.
- Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed46_20260925`; predictions `eval_validation/epoch_3/pathvqa_predictions.json`; summary `eval_validation/epoch_3/pathvqa_summary.json`.
- Three-seed exploratory summary using seed44 exact reported58.5717 and rounded seed45/46 57.17/57.58: Overall approximately **57.77 +/-0.72 sample SD**, range1.40. Free-form27.0262/25.43/25.08 gives approximately25.85 +/-1.04. Recompute from raw summaries before publishing precision. Historical QDPT Overall59.1522 +/-1.7528; V1 mean is approximately1.38 lower, observed SD lower, parameter count76.11% lower. This is a parameter/performance/observed-variability tradeoff, not a no-loss stability fix; three seeds do not establish universal stability and historical normalization protocols are unverified. Historical CoCoOp56.3136 +/-1.1367: V1 mean approximately1.46 higher with2.14x parameters, all3 matched-seed point estimates higher, no seed45/46 paired statistics supplied.
- Freeze normalized V1 as reference. No additional training launched. Design candidates documented separately; preserve all old results and deviation labels.

### 2026-09-25 - V2 per-position layer mixing seed44 completed (no demonstrated gain)

- Exact experiment: `pathvqa_v2_layer_mix_prefix_p20_norm_fixed_seed44`; PathVQA model seed44/data seed42, intended matched3 epochs/fixed epoch3 complete Validation6259 questions/832 images. Controlled change versus normalized V1: add60 trainable all-one-initialized alpha[20,3] coefficients to mix existing3 output components independently at each P20 position; keep one shared output bias. Configured total1,865,023 parameters, alpha LR1e-4, other settings unchanged. User-pasted final results; executing commit, final alpha/gradient diagnostics, initialization-equivalence outputs, train runtime/peak memory not included. No Test/other seeds.
- Overall **58.0764**, Yes/No **90.3040**, Free-form **25.9413**; types how10.0775,other7.1429,what21.0361,when0,where64.0587,why4.7619,yes/no90.3040. Standalone image-clustered95%CI[56.62,59.50],832 clusters; standalone bootstrap settings not supplied.
- Paired V2 minus V1, image-cluster bootstrap10000,seed42. Overall n6259/clusters832: V158.5717,delta-0.4953,V2-only217/V1-only248,CI[-1.2189475167666033,0.2228243787162268]. Yes-No n3125/clusters810: V190.2080,delta+0.0960,93/90,CI[-0.737197224895733,0.966183574879227]. Free-form n3134/clusters821: V127.0262,delta-1.0849,124/158,CI[-2.2284144420138943,0.060848073412388286]. What n2548/clusters817: V121.9780,delta-0.9419,88/112,CI[-2.1730382293762576,0.27910964132963584]. Where n409/clusters408: V166.7482,delta-2.6895,32/43,CI[-6.862745098039215,1.466992665036675]. Subgroups exploratory; all supplied intervals include0, neither established harm nor equivalence.
- Timing seconds: TTFT n6259,mean0.050350,p500.050236,p950.053433,min0.030205,max0.349640; TPOT0.016425seconds/token,60.884tokens/sec; request mean0.095147,p500.084730,p950.136819,min0.052008,max0.390622. Do not infer speedup versus different historical runtime conditions.
- Output root: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_layer_mix_prefix/pathvqa_v2_layer_mix_prefix_p20_norm_fixed_seed44_20260925`; predictions `eval_validation/epoch_3/pathvqa_predictions.json`; summary `eval_validation/epoch_3/pathvqa_summary.json`.
- Decision: keep normalized V1 as reference; no observed advantage justifies promoting this60-parameter variant or automatically adding seeds/tuning. Overall net31 fewer correct, including34 fewer Free-form and3 more Yes-No. This specific learned per-position mixing has no demonstrated gain; not proof that freedom/capacity is generally unnecessary or that V1's output is optimal. Alpha trajectories, across-position differences and effective shifts remain unexamined from this excerpt, so do not attribute the result to alpha collapse, harmful specialization or inadequate LR.

### 2026-09-25 - V2 seed44 alpha read-only checkpoint audit completed

- Target: completed V2 `pathvqa_v2_layer_mix_prefix_p20_norm_fixed_seed44`, PathVQA model seed44/data seed42 epoch3. Controlled operation: read checkpoint alpha/output weights and93 existing diagnostic records; no model forward, optimizer step, training, Validation, Test or new seed. No new accuracy; V2 remains58.0764 Overall/90.3040 Yes-No/25.9413 Free-form. Source is user-pasted audit report; no independent raw artifact retrieval this turn.
- Final alpha change-from-one RMS0.0136534,maximum absolute change0.03317368; change energy59.648% common across positions and40.352% position-varying. This40.352% is a fraction of a small parameter change, not a percentage of model output or performance contribution. Final columns5/11/17: means1.01014495/1.00657051/1.01369260; across-position std0.009125557/0.0049913431/0.010838717; minima0.99295413/0.99801952/0.99595964; maxima1.02968097/1.01748502/1.03317368. Corresponding output weight Frobenius norms1.3595457/0.75398143/1.4094597.
- W-weighted effective-mapping across-position relative difference **R=0.0094413683** (approximately0.944%). This is variation around the position-mean mapping within V2, not a V2-versus-V1 mapping difference and not measured sample-level shift difference.
- Logged steps0/920/1840 (epochs0/1.496591/2.993182): alpha-change RMS0/0.011422552/0.013653374; clipped pre-optimizer alpha gradient norms0.0000554972158665/0.0185996729031/0.0119410334620. Means step9201.008302/1.005858/1.011549 and std0.007319/0.00443663/0.00903018. Step1840 means1.010145/1.006571/1.013693 and std0.00912552/0.00499132/0.0108387. Alpha is active but remains near shared mixing; no strong learned position specialization demonstrated. The whole V2 network was jointly retrained, so its accuracy difference cannot be attributed solely to terminal alpha magnitude.
- No saved c, per-layer b_l or per-position shifts: sample-level dynamic-offset differences cannot be recovered without a new forward, which was not performed. Do not infer a failed gradient path, prove that extra freedom is unnecessary, or conclude that higher alpha LR would help. Initializing multiplicative unit-scale alpha at1 with LR1e-4 may limit finite-budget exploration, but optimization constraint versus task preference is not distinguished here.
- Checkpoint: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_layer_mix_prefix/pathvqa_v2_layer_mix_prefix_p20_norm_fixed_seed44_20260925/checkpoints/epoch_3/visual_selection_layer_mix.pt`; trajectory `v2_diagnostics.jsonl` at run root. Audit output: same run root plus `diagnostics/alpha_readonly_20260925_213130`. Full20x3 matrix in user-provided audit report. Preserve V1 reference and leave V2 closed without automatic LR scans/new seeds.

### 2026-09-26 - V3 postvisual conditional P20 seed44 completed (no demonstrated improvement)

- Exact experiment: `pathvqa_v3_postvisual_prefix_p20_norm_fixed_seed44`; PathVQA model seed44/data seed42, matched3 epochs and fixed epoch3 complete Validation6259 questions/832 images. Controlled change from normalized V1: move same20 conditional Prompt tokens after complete image segment and before real question, retain architecture and1,864,963 trainable parameters. Reported Git commit `e4662ca2fb0872bee13d2babd7de1346c4fd1799`. User-pasted result, no independent raw artifact retrieval. Exact run output directory not supplied; do not infer timestamp/suffix. No new Test/other-seed results supplied.
- Overall58.2361,Yes-No90.5920,Free-form25.9732. Types how7.7519,other14.2857,what21.0754,when0,where64.7922,why0,yes/no90.5920. Standalone clustered95%CI[56.7638,59.6615],iterations2000,seed42,832 image clusters.
- V3 minus normalized V1 paired bootstrap10000,seed42: Overall -0.3355,V3-only255/V1-only276,CI[-1.075118120428111,0.39301247837220044],clusters832; Yes-No +0.3840,116/104,CI[-0.541234564309921,1.343161880396546],clusters810; Free-form -1.0530,139/172,CI[-2.1592232954049875,0.031271749688334106],clusters821; what -0.9027,106/129,CI[-2.0875748119096253,0.2773513217140853],clusters817; where -1.9560,31/39,CI[-5.882352941176471,1.9607843137254901],clusters408. Deltas copied from unrounded calculation as reported. Subgroups exploratory. All intervals include0: no established gain/harm/equivalence, and no proof of noninferiority.
- Training runtime6477.7823sec; peakGPU25010671104bytes; inference timing/final trajectory not supplied. Net21 fewer correct than V1,12 more Yes-No and33 fewer Free-form. V1 remains reference; do not promote V3 or auto-add seeds/position scans. Structural inability of front Prompt to read later vision tokens exists, but removing it did not improve this tested run; not an established performance bottleneck.
- Mechanism boundary: condition-question mismatch still supplies evidence of checkpoint dependence; it does not establish necessity of question conditioning after retraining or locate a remediable defect. A wrong condition can be worse than a model trained without that condition. V3 does not invalidate previous mismatch measurements; they address different questions. Next work should target observed optimization/generalization/answer errors, not more interface changes without evidence.

### 2026-09-26 - Normalized V1 seed44 stratified fitting audit completed

- Exact target: `pathvqa_v1_norm_fixed_seed44_fit_audit`; fixed normalized V1 seed44/data seed42 epoch3 checkpoint, diagnostic commit `b845e07d1e9b3ea7ab6981e4eac23dff7d62695f`, PyTorch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0. Read-only scope: fixed seed42 Train and Validation samples, answer-free greedy generation, teacher-forced CE, existing trajectory parsing and exported error-review examples. No training, parameter update, optimizer step, checkpoint write, Test, or additional seed. Validation predictions were reused. Output: `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/diagnostics/pathvqa_v1_norm_fixed_seed44_fit_audit_20260926`; manifest SHA256 `5ba0ae685ff6570e509f37f93a7990f4050a848d96883ca001082fa27dfda930`.
- Sampling is exactly256 questions and256 distinct images per split: Yes/No96, what96, where48, other16, no shortage. These stratified totals are **not official Overall**. Train/Validation sampled accuracy: total61.7188/53.1250; Yes/No96.8750/87.5000; what25.0000/20.8333; where75.0000/64.5833; other31.2500/6.2500 (other n=16 each). Corresponding answer-body question-equal CE: total0.9572/1.2061; Yes/No0.1346/0.2978; what1.8493/2.1466; where0.3484/0.6361; other2.3672/2.7226. Token-equal total CE is1.7514/1.8038. Template CE is small (about0.05 total), so the difficulty is concentrated in answer content rather than end/template tokens.
- Answer-length stratification, Train/Validation: one-token accuracy91.9118/82.2581 with CE0.3060/0.4999; two-token26.0870/35.4839 with CE1.8146/1.9281; 3+ token27.8351/22.7723 with CE1.6670/1.8589. Length is strongly associated with task/type and frequency, so this is descriptive rather than an isolated length effect.
- Training-answer frequency stratification shows a dominant frequency effect. For answers occurring1,2-5,6-20,21+ times in Train, sampled Train accuracy is2.7027/8.3333/33.3333/84.1808 with question-equal CE2.7219/2.6158/1.3820/0.3184; Validation accuracy is0/0/15.3846/74.8603 with CE2.3958/2.3615/2.2056/0.4868. These listed Validation buckets cover217/256; the existing summary omitted an explicit bucket for39 answers unseen in Train, so their aggregate accuracy/CE is **missing**, not inferred. The frequency association is confounded by answer type/length and is not itself causal.
- Split audit found zero overlapping image IDs but37 exact normalized question-answer strings across different images, mostly generic Yes/No, organ/system and `what is present`/`where is this` patterns. This is not image leakage; it does mean wording/label repetition contributes to both splits.
- Existing training trajectory has92 Trainer log records and93 diagnostic records; early checkpoints are absent. Epoch loss means0.88219,0.70997,0.64900; epoch3 begins0.7253 and ends0.6235. Last20% loss mean0.63887 (p10/p50/p90 0.5845/0.6415/0.6902) with preclip total grad-norm mean0.83881. Offset/P20 RMS grows from epoch1 mean0.1518 to epoch2 0.3445 and epoch3 0.3598; last20% mean0.3532. All trainable groups retain finite post-global-clip gradients. Loss continues downward without a late upturn, but no intermediate Validation checkpoints exist, so this alone neither proves more epochs will improve Validation nor excludes emerging overfit.
- Fixed Free-form review set was20 wrong+5 correct from each split. The user stopped further image review after numeric evidence was sufficient. Already inspected/prediction-text evidence contains many substantive organ/system/pathology errors (for example liver→gastrointestinal/endocrine, esophagus→colon, lung→brain) plus several granularity or official exact-match near misses (`due to vertebral column trauma`→`due to trauma`, liver→hepatobiliary, detailed metastatic-spleen description→`spleen`). Complex histology remains medically uncertain. Therefore scoring/supervision wording contributes, but it does not explain the broad low Train what accuracy or the majority of clear content errors.
- Interpretation: this sample does **not** support ordinary severe Train-fit/Validation-generalization overfit as the leading limitation. Open-ended identification is already weak on seen training examples (what25.0%; non-Yes/No groups are not close to saturation), and rare training answers are barely learned. Train→Validation gaps remain present (total8.59 points; what4.17; where10.42; Yes/No9.38), so generalization is also imperfect. Evidence most strongly supports residual optimization/sample-efficiency underfitting, with answer-frequency imbalance and exact-match semantics as secondary limitations.
- Single priority recommendation: before changing structure or supervision, run one controlled **longer normalized V1 seed44 training** experiment (suggested5 epochs from scratch, same architecture/data/objective/LR groups and fixed evaluation protocol, with schedule extended consistently to the new budget). This is the lowest-complexity test of the observed continuing loss decline and poor Train open-answer fit. It may improve memorization more than rare-answer Validation generalization; therefore the result must be judged on full Validation plus the same fixed Train/Validation probe, not training loss alone. This is a recommendation only; no new run is authorized or started.

### 2026-09-26 - V1 seed44 five-epoch controlled training completed

- Exact experiment `pathvqa_v1_norm_fixed_5ep_seed44`; PathVQA model seed44/data seed42, from-scratch budget3->5 epochs with3% warmup and linear decay extended to new endpoint; architecture/learning-rate groups/corrected accumulation otherwise intended unchanged. Primary checkpoint fixed epoch5, not selected best epoch. Trainable1,864,963 verified in pasted audit. Source user attachment; final training commit/runtime/peak memory not included. No Test/other seeds. Output root `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_norm_fixed_5ep_seed44_20260926_2`, checkpoint `checkpoints/epoch_5`, predictions/summary `eval_validation/epoch_5/pathvqa_predictions.json` and `pathvqa_summary.json`.
- Validation6259/832 images: **59.3386 Overall /90.8800 Yes-No /27.8877 Free-form**. Types how10.8527,other14.2857,what22.0565,when0,where72.3716,why0,yes/no90.8800. Standalone clustered95%CI[57.91,60.75],832clusters; standalone bootstrap settings not supplied.
- Paired5ep minus3ep,10000 cluster resamples,seed42: Overall+0.7669,5-only304/3-only256,CI[0.0,1.537031889946628],n6259/clusters832; Yes-No+0.6720,128/107,CI[-0.25682389168782616,1.607744935944901],n3125/clusters810; Free-form+0.8615,176/149,CI[-0.38684719535783363,2.0867285649537948],n3134/clusters821; what+0.0785,122/120,CI[-1.222891749134843,1.3297341201714699],n2548/clusters817; where+5.6235,49/26,CI[1.4705882352941178,9.75609756097561],n409/clusters408. Overall lower endpoint equals0, not strictly positive. Subgroups exploratory. Net48 correct gain includes21 Yes-No,27 Free-form; where contributes23 net and what2. Does not show broad resolution of open-ended what/long-tail learning.
- Timing seconds TTFT n6259 mean0.0528,p500.052467,p950.054904,min0.037625,max0.350456; TPOT0.020013,49.969tokens/sec; request mean0.106394,p500.093224,p950.155598,min0.063949,max0.427106. Not controlled against earlier runtime/hardware.
- Fit audit completed at `fit_audit_epoch_5`, declared256 train+256 validation, no training/Test. Pasted manifest SHA256 `67a55e35d0dcbcb9b150bf34336c3156f36a1cbccac240fc93c01d32da0ec330` differs from original `5ba0ae685ff6570e509f37f93a7990f4050a848d96883ca001082fa27dfda930`; pending CPU-only identity comparison of split/question/image IDs and reference content to establish identical rows. Serialization/metadata differences can change hash, so do not infer resampling solely from mismatch. Following comparisons are as reported, pending that check; full Validation conclusions unaffected.
- Fit Train groups Yes-No/what/where/other/sample-total accuracy3ep->5ep:96.8750->94.7917,25->27.0833,75->81.25,31.25->25,61.7188->62.5. Body question-equal CE respectively0.134619->0.106542,1.849292->1.556281,0.348401->0.206891,2.367175->2.107551,0.957240->0.794073.
- Fit Validation corresponding accuracy87.5->90.625,20.8333->23.9583,64.5833->70.8333,6.25->6.25,53.125->56.6406. Body CE0.297815->0.282153,2.146645->2.014504,0.636146->0.674273,2.722591->2.396509,1.206112->1.137455. These stratified sample totals are not official Overall; where accuracy improved despite worse mean reference CE. No new frequency-bucket statistics supplied, so no claim rare-answer generalization fixed. PIL truncated-read warning occurred; no reported interruption, audit completed all rows.
- Interpretation: positive point-estimate evidence for longer budget/schedule on seed44 without more parameters; stronger than V2/V3 exploratory results, but not proof of guaranteed further-epoch gains or improved multi-seed mean. Preserve3ep three-seed reference and5ep single-seed candidate separately. Priority candidate is same5ep protocol seed45 to check repeatability rather than immediately extending to8/10 epochs; no GPU operation launched here.
- Correction to the fit-audit caveat above: the new manifest file hash changed because the replay artifact records source-manifest metadata, but the completed `compare_pathvqa_v1_fit_audits.py` comparison requires identical sets of256 question IDs per split and verifies question, reference, image ID and stratum for every row before producing the reported deltas. Therefore the compared sample contents were fixed; the differing whole-file SHA is not evidence of resampling.

### 2026-09-26 - Five-epoch V1 seed45 partial result received

- Associated with currently authorized `pathvqa_v1_norm_fixed_5ep_seed45` by conversation/plan context; pasted JSON omits explicit experiment/seed/output identity, pending full summary confirmation. PathVQA Validation, model seed45/data seed42, intended matched5 epochs/fixed epoch5; same normalized V1 architecture1,864,963 parameters. Controlled variable versus5ep seed44 is initialization; versus3ep seed45 is training budget and corresponding schedule. User reports **58.5077 Overall /90.4320 Yes-No /26.6752 Free-form**. Per-question scores, paired CI, diagnostics, runtime, executing commit and exact output path not provided. Do not invent timestamp/suffix. No GPU operations executed by assistant.
- Conditional on this being planned5ep seed45: versus rounded3ep57.17/88.9920/25.43, changes approximately+1.34/+1.4400/+1.25. Five-epoch seeds44/45 Overall59.3386/58.5077 give mean58.92315 (report58.9232),gap0.8309; Free-form mean27.28145. Three-epoch same two seeds mean approximately57.87,gap1.40. Both observed matched seeds improve, supporting continuation to an unchanged5ep seed46 candidate rather than new structure/LR scan, but this message does not authorize a new GPU run. Two-seed summary does not establish variance reduction or replace full3-seed reporting.

### 2026-09-27 - Five-epoch V1 seed46 result and three-seed summary

- Associated with planned `pathvqa_v1_norm_fixed_5ep_seed46` by current authorized plan/conversation; pasted result omits explicit identity/path, pending full report confirmation. PathVQA model seed46/data seed42, intended matched5 epochs/fixed epoch5, normalized V1 with1,864,963 trainable parameters; only seed differs from five-epoch44/45. User supplies **58.7314 Overall /90.3360 Yes-No /27.2176 Free-form**. Types how10.0775,other7.1429,what21.8603,when0,where68.7042,why4.7619,yes/no90.3360. Standalone95%image-cluster CI[57.2346,60.0702],iterations2000,seed42,832clusters. Exact output path, executing commit, runtime/memory, paired3ep comparison and fit audit not supplied; do not invent these. Assistant performed CPU-only ledger/statistics work, no GPU operations.
- Five-epoch seeds44/45/46 reported59.3386/58.5077/58.7314: Overall **58.8592 +/-0.4299 sample SD**, range0.8309. Free-form27.8877/26.6752/27.2176: **27.2602 +/-0.6074**. Seed45/46 identity association remains based on plan until exact run metadata supplied. No Test scores or variance significance test. All three point estimates exceed respective3ep V1 scores; seed46 gains approximately1.15 Overall and2.14 Free-form versus rounded3ep57.58/25.08.
- Compared with historical final QDPT Sandwich59.1522 +/-1.7528, mean is0.2930 points lower, observed SD lower, parameter count76.11% lower (1.865M versus7.805M), but five versus three epochs and historical normalization/runtime provenance differ. Old all-after placement58.9658 +/-0.4799 also exists; do not frame V1 as uniquely low-variance against only the high-variance ordering. No noninferiority/equivalence claim from this descriptive comparison. Current V1 is1.865M, not1M. Distance to59 mean is0.1408 points; compression to1M remains untested and cannot be promised score-neutral.

### 2026-09-27 - V1 unified Visual20 seed44 first launch failed before training

- Exact experiment target: `pathvqa_v1_visual20_lr1e4_norm_fixed_5ep_seed44`; PathVQA model seed44/data seed42, intended normalized five-epoch Visual20 experiment. The user-launched first attempt failed during model construction before real-batch GPU preflight or any optimizer step, so it has no checkpoint or Validation score. Exact allocated output suffix/path was not included in the returned excerpt and is not inferred.
- Failure: after the subclass consolidated and deleted `visual_s8`/`visual_av10`, its ready-state `trainable_parameter_groups()` called the parent implementation before removing the old group keys. The parent immediately dereferenced the deleted `visual_s8`, raising `AttributeError: 'VisualSelectionPrefixVisual20Model' object has no attribute 'visual_s8'`. Initialization audits before that point showed the expected original V0/V1 seed44 tensors; they are not performance results.
- Fix: the Visual20 subclass now directly returns the exact six intended groups (`p20`, `visual_prompt20`, `question_context`, `maps`, `layer_condition`, `prefix_output`) instead of calling the split-Visual18 parent grouping after conversion. No architecture, initialization, learning rate, schedule, data, evaluation or parameter-budget choice changed. Retry remains user-executed; the failed attempt must not enter score tables.

### 2026-09-27 - Unified Visual20 five-epoch seed44 completed (negative result)

- Exact experiment: `pathvqa_v1_visual20_lr1e4_norm_fixed_5ep_seed44`; PathVQA model seed44/data seed42, fixed epoch5 Validation. Joint change from five-epoch normalized V1: layer-index17 Visual18 S8@3e-5 + Av10@1e-4 replaced by one Visual20@1e-4. Expected/code-audited parameters1,867,011; runtime parameter-audit excerpt not supplied. Local implementation preserves first18 initial rows and shared initial tensors, initializes extra2 using a private CPU generator with global RNG assertions. User result does not include those runtime audit lines. Executing commit/training runtime/peak memory not supplied.
- Output `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual20_lr1e4_norm_fixed_5ep_seed44_20260927_1`; checkpoint `checkpoints/epoch_5`; predictions/summary `eval_validation/epoch_5/pathvqa_predictions.json` and `pathvqa_summary.json`. Training completed following separately recorded construction-failure fix. No Test or other seeds.
- Validation6259 questions/832 images: Overall57.7249, Yes-No90.5920, Free-form24.9521. Types how10.0775,other14.2857,what20.4867,when0,where59.6577,why4.7619,yes/no90.5920. Standalone image-cluster95%CI[56.25,59.06]; standalone bootstrap count/seed not supplied.
- Paired versus five-epoch V1 seed44, image-cluster10000 resamples seed42, variant minus baseline: Overall59.3386->57.7249 delta-1.6137, variant-only230/baseline-only331, CI[-2.427689989764367,-0.8013542889149685], n6259/clusters832. Yes-No90.8800->90.5920 delta-0.2880,107/116,CI[-1.2428397325208105,0.6707283141687651],n3125/clusters810. Free-form27.8877->24.9521 delta-2.9355,123/215,CI[-4.2262279642059495,-1.6702244159201411],n3134/clusters821. what22.0565->20.4867 delta-1.5699,103/143,CI[-2.886164724567322,-0.2742919848429594],n2548/clusters817. where72.3716->59.6577 delta-12.7139,15/67,CI[-16.87041564792176,-8.557457212713937],n409/clusters408. Deltas preserved as reported from unrounded scores. Subgroups exploratory.
- Timing seconds: TTFT n6259 mean0.048788,p500.04895,p950.051408,min0.030001,max0.325883; TPOT0.016146,61.935tokens/sec; request mean0.092351,p500.082151,p950.134934,min0.050667,max0.552406. No controlled hardware timing comparison.
- Interpretation: clear validation degradation for this checkpoint/configuration, dominated by Free-form (92 of101 net lost correct answers; where52 and what40). Does not isolate token-count effect: first8 visual rows also changed LR3e-5->1e-4. Does not establish18 as an intrinsically special count or prove two semantic roles. Preserve original five-epoch V1. Candidate single-variable bridge is18 tokens all@1e-4: versus original isolates LR; versus Visual20 isolates added rows/count at matched LR. Proposed only, not implemented or launched. Deep-per-layer and combined configurations remain untested; do not automatically proceed with combined Visual20.

### 2026-09-27 - Deep Visual5 layers16-23 five-epoch seed44 completed (negative result)

- Exact experiment `pathvqa_v1_deep_visual5_l16_23_norm_fixed_5ep_seed44`; PathVQA model seed44/data seed42, normalized V1 fixed epoch5. Replaces entire layer17 Visual18 with independent static5 prompts per block at zero-based16-23, inserted/removed within each block; uniform visualLR1e-4, Normal(0,0.02). Planned/code-audited trainable1,887,491; runtime parameter/init audit, executing commit, training runtime and peak memory not present in returned excerpt. Joint layout/count/LR change, not a one-factor test of depth. No Test/other seeds.
- Exact output `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_deep_visual5_l16_23_norm_fixed_5ep_seed44_20260927`; checkpoint `checkpoints/epoch_5`, predictions/summary `eval_validation/epoch_5/pathvqa_predictions.json` and `pathvqa_summary.json`.
- Validation6259 questions/832 images: Overall58.2042, Yes-No89.5680, Free-form26.9304. Types how10.0775,other14.2857,what21.1538,when7.6923,where70.4156,why4.7619,yes/no89.5680. Standalone image-cluster95%CI[56.68,59.60]; standalone iterations/seed not supplied.
- Paired variant minus original five-epoch V1 seed44, image-cluster10000 resamples seed42: Overall59.3386->58.2042 delta-1.1344,variant-only260/baseline-only331,CI[-1.9743189540186785,-0.2986012887002986],n6259/clusters832; Yes-No90.8800->89.5680 delta-1.3120,94/135,CI[-2.270516509395064,-0.35368922772772216],n3125/clusters810; Free-form27.8877->26.9304 delta-0.9572,166/196,CI[-2.3603741961892157,0.393191242506929],n3134/clusters821; what22.0565->21.1538 delta-0.9027,134/157,CI[-2.4125764319287883,0.5969020805188813],n2548/clusters817; where72.3716->70.4156 delta-1.9560,27/35,CI[-5.853658536585366,1.7156862745098038],n409/clusters408. Preserve deltas calculated from unrounded values. Subgroups exploratory.
- Timing seconds TTFT count6259 mean0.0495,p500.049638,p950.052236,min0.030321,max0.311212; TPOT0.015716,63.629tokens/sec; request mean0.093199,p500.082844,p950.139003,min0.050408,max0.397563. Hardware-controlled speed comparison unavailable.
- Interpretation: Overall and Yes-No paired95% intervals below zero for this checkpoint comparison; anticipated Yes-No improvement not observed. Net71 fewer correct, including41 Yes-No and30 Free-form. Free-form/what/where intervals include zero, which does not establish equivalence. Deep5 exceeds Visual20 Overall point estimate by0.4793, but no direct paired comparison provided. Both replacements underperform original; cannot infer18 is intrinsically optimal, split groups have semantic roles, or identify LR versus topology as causal. Checkpoint bootstrap addresses evaluation sample uncertainty, not multi-seed training variance. Keep original five-epoch V1 as main candidate; no automatic combined run. A remaining optional explanatory run is original18 with both groupsLR1e-4, keeping initial values fixed; no new run started.

### 2026-09-27 - Original Visual18 uniform low learning rate five-epoch seed44 completed

- Exact experiment `pathvqa_v1_visual18_uniform_lr3e5_norm_fixed_5ep_seed44`; PathVQA model seed44/data seed42, fixed epoch5 normalized V1. Only intended training change: Av10 LR1e-4->3e-5, retaining S8@3e-5, original18 rows, order, initialization and layer17 insertion/removal. Expected unchanged1,864,963 trainable parameters; executing commit, runtime init/parameter audits, training runtime and peak memory absent from result excerpt. No Test/other seeds.
- Output `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual18_uniform_lr3e5_norm_fixed_5ep_seed44_20260927`; checkpoint `checkpoints/epoch_5`, predictions/summary `eval_validation/epoch_5/pathvqa_predictions.json` and `pathvqa_summary.json`.
- Validation6259 questions/832 images: Overall57.9805, Yes-No88.5760, Free-form27.4729. Types how12.4031,other14.2857,what22.0565,when7.6923,where68.2152,why4.7619,yes/no88.5760. Standalone image-cluster95%CI[56.45,59.41], standalone iterations/seed not supplied.
- Paired variant minus original five-epoch V1 seed44, image-cluster10000 resamples seed42: Overall59.3386->57.9805 delta-1.3580,variant-only265/baseline-only350,CI[-2.150894761650306,-0.5694651213770362],n6259/clusters832; Yes-No90.8800->88.5760 delta-2.3040,82/154,CI[-3.243447564889801,-1.347879789915931],n3125/clusters810; Free-form27.8877->27.4729 delta-0.4148,183/196,CI[-1.7555297581218563,0.8795044352938762],n3134/clusters821; what22.0565->22.0565 delta0,143/143,CI[-1.377144821156041,1.402523699264845],n2548/clusters817; where72.3716->68.2152 delta-4.1565,30/47,CI[-8.51581508515815,0.0],n409/clusters408. Deltas as reported from unrounded scores. where upper endpoint equals0, not strictly below0; subgroup analysis exploratory.
- Timing seconds TTFT n6259 mean0.048301,p500.048458,p950.050795,min0.028886,max0.311557; TPOT0.015563,64.255tokens/sec; request mean0.091439,p500.080972,p950.140486,min0.048637,max0.545145. No controlled hardware speed conclusion.
- Interpretation: matched-layout low-LR control underperforms original for this seed/checkpoint; Overall and Yes-No paired95%CI below0. Of85 net lost correct,72 are Yes-No and13 Free-form. what total unchanged but286 questions switch correctness, so equal accuracy does not mean unchanged behavior. Supports retaining original LR allocation over tested uniform3e-5 at five epochs; does not establish split semantic roles, necessity versus every uniform LR, or that18 is optimal. Lower LR and fixed training budget remain linked: current outputs cannot distinguish slower optimization from beneficial heterogeneous dynamics. Existing uniform-high control uses20 rows and remains count-confounded. Multi-seed robustness of ablation not tested. Deep10+10 stays an untested candidate, not guaranteed rescued by this result. No GPU operation launched by assistant.

### 2026-09-28 - Final exploration: deep per-layer10+10 completed; exploration closed

- Exact experiment `pathvqa_v1_deep_visual20_split_lr_l16_23_norm_fixed_5ep_seed44`; PathVQA model seed44/data seed42, normalized V1 from-scratch five epochs, primary fixed epoch5. Replaces original layer17 Visual18 with independent10 low-LR3e-5 +10 high-LR1e-4 prompts at each zero-based block16-23, inserted/removed within each block. Expected/code-audited2,010,371 trainable parameters; runtime count/init audit, executing commit, training runtime and peak memory not supplied in returned evaluation excerpt. No Test or additional seeds.
- User-supplied complete result preserved below, including exact output/checkpoint/predictions/summary paths, all subgroup statistics, both paired comparisons and timing. Standalone CI resampling settings absent; paired comparisons use10000 image-cluster resamples,seed42.
- Overall57.2935 /Yes-No89.4720 /Free-form25.2074. Against original five-epoch V1: Overall-2.0451 CI[-2.891839377995702,-1.2313710989207682], net128 fewer correct (44 Yes-No,84 Free-form). Against Deep5: Overall-0.9107 CI[-1.6792105836686682,-0.14593687456831492], Free-form-1.7230 CI[-2.9940591853190495,-0.45042514424536934], where-9.5355 CI[-14.425427872860636,-4.634146341463414]. Mixed learning rates did not rescue this tested deep configuration; comparison also changes per-layer token count and initialization, so cannot isolate LR or capacity effects. Original8+10 remains empirically preferred among tested settings; no proof that18 or split8/10 is intrinsically optimal, or that the two groups have distinct semantic roles. Uniform-low original18 is the direct matched-layout LR control; other variants change multiple factors. Paired CIs concern fixed checkpoints/evaluation sampling, not multi-seed superiority of all variants.
- As explicitly agreed, this is the final exploration. No further training, retries, tuning, seeds, Test or compression runs scheduled. Retain normalized five-epoch original V1 with1,864,963 parameters and previously reported three-seed mean58.8592/sampleSD0.4299 (seed45/46 full provenance caveats remain in prior records). Ledger updates only, no ledger-only commit/push. Assistant ran CPU-only file operations.

<details>
<summary>Complete user-supplied final experiment output</summary>

```text
========== PathVQA Evaluation ==========
Overall Accuracy: 57.29
Yes/No Accuracy: 89.47
Free-form Accuracy: 25.21
Per Question Type: {'how': 7.7519, 'other': 7.1429, 'what': 20.7221, 'when': 7.6923, 'where': 60.8802, 'why': 4.7619, 'yes/no': 89.472}
Image-clustered 95% CI: [55.81, 58.68] clusters=832
TTFT: {'count': 6259, 'mean': 0.05122, 'p50': 0.05124, 'p95': 0.056029, 'min': 0.03131, 'max': 0.286374}
TPOT: 0.016314 s/token, 61.296 token/s
Request Latency: {'count': 6259, 'mean': 0.097981, 'p50': 0.086085, 'p95': 0.148184, 'min': 0.052093, 'max': 0.333849}
Predictions: /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_deep_visual20_split_lr_l16_23_norm_fixed_5ep_seed44_20260928/eval_validation/epoch_5/pathvqa_predictions.json
Summary: /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_deep_visual20_split_lr_l16_23_norm_fixed_5ep_seed44_20260928/eval_validation/epoch_5/pathvqa_summary.json
[PATHVQA_PAIRED_COMPARISON] group=overall n=6259 clusters=832 baseline=59.3386 variant=57.2935 delta=-2.0451 variant_only=253 baseline_only=381 ci={'confidence_level': 0.95, 'lower': -2.891839377995702, 'upper': -1.2313710989207682, 'iterations': 10000, 'seed': 42, 'image_clusters': 832}
[PATHVQA_PAIRED_COMPARISON] group=yes_no n=3125 clusters=810 baseline=90.8800 variant=89.4720 delta=-1.4080 variant_only=84 baseline_only=128 ci={'confidence_level': 0.95, 'lower': -2.2955182696627925, 'upper': -0.5403558521792307, 'iterations': 10000, 'seed': 42, 'image_clusters': 810}
[PATHVQA_PAIRED_COMPARISON] group=free_form n=3134 clusters=821 baseline=27.8877 variant=25.2074 delta=-2.6803 variant_only=169 baseline_only=253 ci={'confidence_level': 0.95, 'lower': -4.096656956753147, 'upper': -1.2867313825662108, 'iterations': 10000, 'seed': 42, 'image_clusters': 821}
[PATHVQA_PAIRED_COMPARISON] group=what n=2548 clusters=817 baseline=22.0565 variant=20.7221 delta=-1.3344 variant_only=138 baseline_only=172 ci={'confidence_level': 0.95, 'lower': -2.8275587415372363, 'upper': 0.19107127432335272, 'iterations': 10000, 'seed': 42, 'image_clusters': 817}
[PATHVQA_PAIRED_COMPARISON] group=where n=409 clusters=408 baseline=72.3716 variant=60.8802 delta=-11.4914 variant_only=27 baseline_only=74 ci={'confidence_level': 0.95, 'lower': -16.176470588235293, 'upper': -6.862745098039215, 'iterations': 10000, 'seed': 42, 'image_clusters': 408}
[PATHVQA_PAIRED_COMPARISON] group=question_type:how n=129 clusters=104 baseline=10.8527 variant=7.7519 delta=-3.1008 variant_only=2 baseline_only=6 ci={'confidence_level': 0.95, 'lower': -9.21985815602837, 'upper': 1.6666666666666667, 'iterations': 10000, 'seed': 42, 'image_clusters': 104}
[PATHVQA_PAIRED_COMPARISON] group=question_type:other n=14 clusters=8 baseline=14.2857 variant=7.1429 delta=-7.1429 variant_only=0 baseline_only=1 ci={'confidence_level': 0.95, 'lower': -23.076923076923077, 'upper': 0.0, 'iterations': 10000, 'seed': 42, 'image_clusters': 8}
[PATHVQA_PAIRED_COMPARISON] group=question_type:when n=13 clusters=12 baseline=0.0000 variant=7.6923 delta=+7.6923 variant_only=1 baseline_only=0 ci={'confidence_level': 0.95, 'lower': 0.0, 'upper': 25.0, 'iterations': 10000, 'seed': 42, 'image_clusters': 12}
[PATHVQA_PAIRED_COMPARISON] group=question_type:why n=21 clusters=20 baseline=0.0000 variant=4.7619 delta=+4.7619 variant_only=1 baseline_only=0 ci={'confidence_level': 0.95, 'lower': 0.0, 'upper': 15.0, 'iterations': 10000, 'seed': 42, 'image_clusters': 20}
[PATHVQA_PAIRED_COMPARISON] group=question_type:yes/no n=3125 clusters=810 baseline=90.8800 variant=89.4720 delta=-1.4080 variant_only=84 baseline_only=128 ci={'confidence_level': 0.95, 'lower': -2.2955182696627925, 'upper': -0.5403558521792307, 'iterations': 10000, 'seed': 42, 'image_clusters': 810}
[PATHVQA_PAIRED_COMPARISON] group=overall n=6259 clusters=832 baseline=58.2042 variant=57.2935 delta=-0.9107 variant_only=290 baseline_only=347 ci={'confidence_level': 0.95, 'lower': -1.6792105836686682, 'upper': -0.14593687456831492, 'iterations': 10000, 'seed': 42, 'image_clusters': 832}
[PATHVQA_PAIRED_COMPARISON] group=yes_no n=3125 clusters=810 baseline=89.5680 variant=89.4720 delta=-0.0960 variant_only=111 baseline_only=114 ci={'confidence_level': 0.95, 'lower': -0.9964801849112586, 'upper': 0.7840639032483296, 'iterations': 10000, 'seed': 42, 'image_clusters': 810}
[PATHVQA_PAIRED_COMPARISON] group=free_form n=3134 clusters=821 baseline=26.9304 variant=25.2074 delta=-1.7230 variant_only=179 baseline_only=233 ci={'confidence_level': 0.95, 'lower': -2.9940591853190495, 'upper': -0.45042514424536934, 'iterations': 10000, 'seed': 42, 'image_clusters': 821}
[PATHVQA_PAIRED_COMPARISON] group=what n=2548 clusters=817 baseline=21.1538 variant=20.7221 delta=-0.4317 variant_only=143 baseline_only=154 ci={'confidence_level': 0.95, 'lower': -1.7932258097398872, 'upper': 0.9286119141268462, 'iterations': 10000, 'seed': 42, 'image_clusters': 817}
[PATHVQA_PAIRED_COMPARISON] group=where n=409 clusters=408 baseline=70.4156 variant=60.8802 delta=-9.5355 variant_only=36 baseline_only=75 ci={'confidence_level': 0.95, 'lower': -14.425427872860636, 'upper': -4.634146341463414, 'iterations': 10000, 'seed': 42, 'image_clusters': 408}
[PATHVQA_PAIRED_COMPARISON] group=question_type:how n=129 clusters=104 baseline=10.0775 variant=7.7519 delta=-2.3256 variant_only=0 baseline_only=3 ci={'confidence_level': 0.95, 'lower': -5.147058823529412, 'upper': 0.0, 'iterations': 10000, 'seed': 42, 'image_clusters': 104}
[PATHVQA_PAIRED_COMPARISON] group=question_type:other n=14 clusters=8 baseline=14.2857 variant=7.1429 delta=-7.1429 variant_only=0 baseline_only=1 ci={'confidence_level': 0.95, 'lower': -23.076923076923077, 'upper': 0.0, 'iterations': 10000, 'seed': 42, 'image_clusters': 8}
[PATHVQA_PAIRED_COMPARISON] group=question_type:when n=13 clusters=12 baseline=7.6923 variant=7.6923 delta=+0.0000 variant_only=0 baseline_only=0 ci={'confidence_level': 0.95, 'lower': 0.0, 'upper': 0.0, 'iterations': 10000, 'seed': 42, 'image_clusters': 12}
[PATHVQA_PAIRED_COMPARISON] group=question_type:why n=21 clusters=20 baseline=4.7619 variant=4.7619 delta=+0.0000 variant_only=0 baseline_only=0 ci={'confidence_level': 0.95, 'lower': 0.0, 'upper': 0.0, 'iterations': 10000, 'seed': 42, 'image_clusters': 20}
[PATHVQA_PAIRED_COMPARISON] group=question_type:yes/no n=3125 clusters=810 baseline=89.5680 variant=89.4720 delta=-0.0960 variant_only=111 baseline_only=114 ci={'confidence_level': 0.95, 'lower': -0.9964801849112586, 'upper': 0.7840639032483296, 'iterations': 10000, 'seed': 42, 'image_clusters': 810}
experiment      seed    protocol        validation_epoch        validation_accuracy     checkpoint
pathvqa_v1_deep_visual20_split_lr_l16_23_norm_fixed_5ep_seed44  44      fixed_epoch5_validation 5       57.2935 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_deep_visual20_split_lr_l16_23_norm_fixed_5ep_seed44_20260928/checkpoints/epoch_5
[PATHVQA_V1_DEEP20_SPLIT_LR_DONE] output=/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_deep_visual20_split_lr_l16_23_norm_fixed_5ep_seed44_20260928 primary_epoch=5 baselines=v1_59.3386,deep5_58.2042 final_exploration=true test_evaluation=false other_seeds=false
[DONE] 已完成实验目标: pathvqa_v1_deep_visual20_split_lr_l16_23_norm_fixed_5ep_seed44
```
</details>

### 2026-10-09：PathVQA V10三seed五轮Validation完成（负结果；自动关机失败）

实验名：`pathvqa_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44`、`pathvqa_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed45`、`pathvqa_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed46`。数据集PathVQA，固定epoch5完整Validation，6259题/832图；三项按44→45→46执行。受控改动为保留问题编码、三层地图及门控、Visual18/P20，将三份独立LN/64维投影及192维拼接输出头，改为先融合地图、读取单份共同merger Value，再以2560→160→2560 Meta-Net生成共享偏移。沿用已授权V1五轮协议（data seed42、batch2/accum16、归一化修正）；本条成绩及统计来自用户回传，不代表已独立核验远程训练元数据。

| seed | Overall（完整精度） | Yes/No | Free-form | how | other | what | when | where | why |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 44 | 57.70889918517335 | 89.632 | 25.8775 | 9.3023 | 7.1429 | 20.8006 | 0 | 65.2812 | 4.7619 |
| 45 | 55.82361399584598 | 87.904 | 23.8354 | 8.5271 | 14.2857 | 19.3485 | 0 | 58.6797 | 4.7619 |
| 46 | 56.73430260424988 | 89.696 | 23.8673 | 10.8527 | 7.1429 | 19.1915 | 0 | 59.4132 | 4.7619 |

同seed原V1 epoch5配对（Overall主指标，非探索性；10000次图像簇bootstrap、seed42、95%置信度；各6259题/832簇）：

| seed | V1 Overall | V10−V1（pp） | V10独占/V1独占 | McNemar exact p | 配对CI（完整精度） |
| --- | ---: | ---: | ---: | ---: | --- |
| 44 | 59.33855248442243 | -1.6296532992490782 | 285/387 | 9.498132042054199e-05 | [-2.492766371838962, -0.7465026924460755] |
| 45 | 58.507748841668 | -2.6841348458220153 | 267/435 | 2.4107166301275105e-10 | [-3.594676850903095, -1.775974131810465] |
| 46 | 58.7314267454865 | -1.9971241412366183 | 265/390 | 1.1791008224579698e-06 | [-2.854083815283294, -1.1415982749723494] |

三seed均值±样本标准差(ddof=1)：Overall56.7556±0.9428，Yes/No89.0773±1.0166，Free-form24.5267±1.1699；how9.5607±1.1841，other9.5238±4.1239，what19.7802±0.8872，when0±0，where61.1247±3.6183，why4.7619±0，yes/no89.0773±1.0166。原V1 Overall58.8592±0.4299、Free-form27.2602±0.6074；平均Overall下降2.1036pp。三seed配对CI均低于零，不能归为seed44偶然退化；这三个seed的分散程度也没有改善。

修正解释：SLAKE seed44上的简化收益不能推广为原V1头部普遍过度设计。先融合再映射同时改变层身份保留、归一化、瓶颈与优化路径，本次不能独立归因于某一个因素，也不证明两个分别训练的数据集“不相容”。保持原V1为PathVQA参考，不自动追加训练。实际带时间戳输出路径、checkpoint身份、训练耗时/显存及激活诊断本次未回传，待补；预定产物根为`pathvqa/outputs/v10/suite_<timestamp>/`，不得据此猜测实际目录。

自动关机记录：`status=call_failed`，`delay_seconds=600`，`scheduled_unix=1791501232.8998308`，`worker_pid=31559`，`called_at=2026-10-09T07:13:52.899933`，`error=[Errno 8] Exec format error: '/usr/bin/shutdown'`。不能记为已关机。助手未执行GPU或远程关机操作；本条账本保持本地，等待下一次相关代码提交。

### 2026-09-29 - V1A naming correction and V1B implementation prepared

- Explicit naming correction: completed experiment `pathvqa_v1_direct_summary_norm_fixed_5ep_seed44` (879,364 trainable parameters) is now called **V1A**. This adds a name only; its recorded architecture, score, diagnostics and output path are unchanged.
- Prepared, not yet run: **V1B** experiment `pathvqa_v1b_evidence_token_norm_fixed_5ep_seed44`, PathVQA model seed44/data seed42, five epochs with fixed epoch5 Validation. Controlled change versus the normalized five-epoch V1 is only the injection interface: the original full condition head still produces `b=W ReLU(c)+d`, but the sequence becomes `[P20; b; native chat]`; P20 is no longer shifted. Trainable parameter budget remains 1,864,963. There is no score or output path yet.
- V1B preflight is specified to audit 21 prefix positions, attention/labels, mRoPE, visual masks, DeepStack alignment, native embedding preservation, finite evidence-token RMS, all branch gradients, single prefill injection, KV-cache reuse and checkpoint roundtrip. Normal and explicit auto-shutdown launch targets are separate. The shutdown target records stage status and final exit code before scheduling shutdown and records a failed shutdown call.
- Planned comparisons: V1B versus original five-epoch V1 seed44 (59.3386) with image-cluster paired bootstrap 10,000/seed42, and V1B versus V1A when both artifacts are present. V1A versus V1B is not a single-factor comparison because both mapping and injection interface differ. No Test or other seed is scheduled.

### 2026-09-28 - SLAKE normalized V1 five-epoch three-seed results received

- Associated with implemented plan target `slake_v1_norm_fixed_5ep_seeds44_45_46_test`: frozen normalized V1,1,864,963 trainable parameters, model seeds44/45/46 and data seed42, official all-language SLAKE Test, fixed epoch5, no Validation/checkpoint selection. Association is based on plan plus user context; pasted scores do not include exact per-run names, timestamped output paths, sample counts, executing commit, runtime or audits. These provenance fields remain pending and must not be invented. Controlled change versus final PathVQA V1 is dataset/evaluator migration; old QDPT comparisons also differ in architecture and3vs5-epoch protocol.

| Seed | Overall | CLOSED | OPEN | KVQA | VQA | EN | ZH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|44|75.5500|82.6600|70.8300|55.4300|78.4900|77.2900|73.7700|
|45|76.3100|82.6600|72.1000|56.5500|79.2000|77.7600|74.8300|
|46|78.3700|85.7700|73.4500|60.3000|81.0100|78.0400|78.7000|
|Mean|76.7433|83.6967|72.1267|57.4267|79.5667|77.6967|75.7667|
|Sample SD|1.4591|1.7956|1.3102|2.5506|1.2994|0.3790|2.5950|

- Means/sampleSD recomputed from supplied rounded scores and agree with supplied summary. Overall range2.82; EN range0.75,ZH4.93,KVQA4.87. These are overlapping partitions, so high ZH/KVQA variability does not independently identify a causal instability source. No paired predictions or CIs supplied. Do not select only seed46 or confuse its78.37 with historical Full Workspace seed44 same rounded score.
- Historical final Sandwich QDPT SLAKE has76.74/76.65/77.46,mean76.95/sampleSD0.44396,7,805,184 parameters. New minus old mean-0.2067 points; parameter reduction76.1061%. Descriptively similar mean with substantially fewer parameters, but no equivalence/noninferiority claim and observed seedSD is higher, not improved. Historical3ep normalization/provenance differences preclude a clean one-factor comparison. KVQA mean62.17->57.4267 (-4.7433), VQA79.11->79.5667 (+0.4567), subject to old rounded means/protocol caveats. Historical LoRA81.82 remains higher than new mean by5.0767, not a new matched-protocol paired comparison.
- Conclusion: cross-dataset utility/parameter-efficiency evidence, not cross-dataset stability improvement or universal LoRA parity. PathVQA reported58.8592+/-0.4299 and SLAKE76.7433+/-1.4591 must both be reported. Frozen configuration remains fixed; no new structure or hyperparameter search prompted by Test results. Next work is provenance and already planned baseline/electrical/ablation evidence, not extra SLAKE tuning. Assistant performed CPU-only reading/statistics/ledger edits.

### 2026-09-29 - RSVQA-LR untrained base Qwen3-VL Test

- Experiment: `rsvqa_lr_base_qwen3vl_test`; dataset: official-layout RSVQA-LR Test; model seed: not applicable because no trainable/randomly initialized method parameters; training: none; backend: unmodified base Qwen3-VL; implementation commit: `124d3bf4e6f178ff3ab0181c983c3e500bc53481`.
- Protocol: all 10,004 active Test questions over 100 image clusters; each images/questions/answers JSON independently filtered by `active=true` and strictly joined by IDs. Generative answers use short-answer prompts. LR count answers use the original `VocabEncoder(range_numbers=True)` categories before exact matching. OA is question-weighted; AA is the unweighted macro mean of the four question-type accuracies.
- Result: **OA 57.5770**, **AA 58.8947**. Per type: rural/urban 69.0000, presence 63.0457, count 29.8948, comparison 73.6382. Image-clustered OA 95% CI [56.3944,58.7048],100 clusters.
- Output: `/root/autodl-tmp/Qwen3-VL-modify-test/RSVQA/outputs/rsvqa_lr_base_qwen3vl_test_20260929`; predictions `rsvqa_predictions.json`, summary `rsvqa_summary.json`. No checkpoint, training, Test selection, extra seed, or assistant-started GPU operation was involved. Runtime/timing breakdown was not included in the returned excerpt.
- Interpretation: OA and AA differ because the four question types are imbalanced. Count has the lowest accuracy; its sample frequency affects OA but its weight in AA is exactly one quarter. This is the fixed zero-training reference for later matched RSVQA methods, not evidence about adaptation stability.

### 2026-09-29 - RSVQA-LR frozen V1 throughput configuration seed44 completed

- Exact experiment `rsvqa_v1_norm_fixed_5ep_b4a8_seed44`; RSVQA-LR official-layout train57,223 active questions, fixed epoch5 Test10,004 questions/100 images; model seed44/data seed42. Frozen V1 structure1,864,963 planned/audited parameters, microbatch4/accumulation8 versus original2/16 with same effective32; other intended five-epoch protocol unchanged. Executing commit/runtime/memory/init audit not supplied. No Validation evaluation or other seeds.
- Test OA85.0360, AA86.0812; rural_urban92.0000,presence91.0998,count69.1211,comp92.1039. Image-cluster95%OA CI[83.8016,86.2155],100clusters; bootstrap iterations/seed absent from returned excerpt. Count scoring uses official interval mapping, not exact object-count accuracy.
- Compared with frozen base OA57.5770/AA58.8947, descriptive gains +27.4590 OA/+27.1865 AA; type gains +23.0000/+28.0541/+39.2263/+18.4657 respectively. No paired deltas supplied. Large adaptation gain is not attribution to question-guided maps versus static/CoCoOp, nor evidence of superiority over LoRA; same-protocol trained baselines pending.
- Output `/root/autodl-tmp/Qwen3-VL-modify-test/RSVQA/outputs/visual_selection_prefix/rsvqa_v1_norm_fixed_5ep_b4a8_seed44_20260929`; checkpoint intended`checkpoints/epoch_5`; supplied predictions/summary`eval_test/epoch_5/rsvqa_predictions.json` and`rsvqa_summary.json`. Keep b4a8 identity, do not relabel as b2a16.

### 2026-09-29 - PathVQA ablation A: direct summary shared offset completed

- Exact experiment `pathvqa_v1_direct_summary_norm_fixed_5ep_seed44`; model seed44/data seed42, five epochs/fixed epoch5 Validation. Replaces three2560->64 projections and192->2560 head/ReLU with alpha-weighted sum of per-layer normalized summaries, keeping P20 shared-offset interface, layer maps/gates and Visual18. Expected879,364 trainable parameters versus1,864,963 (-52.8482%); actual parameter audit, initial/final alpha and calibration/gradient trajectories not in supplied attachment. Executing commit/train runtime/peak memory also absent. No Test/other seeds.
- Overall55.9035 /Yes-No89.1200 /Free-form22.7824. Against five-epoch originalV1: Overall-3.4351 CI[-4.2897443186618425,-2.5828465737491957]; Free-form-5.1053 CI[-6.581954810677049,-3.6907327575009874]; Yes-No-1.7600 CI[-2.7104807981805163,-0.8038361777048676]. Net215 fewer correct,160 Free-form and55 Yes-No. Full exact scores, subgroup paired CIs, paths, evaluation settings and timing preserved verbatim below.
- Interpretation: the tested direct normalized-summary/scalar replacement does not preserve original accuracy at half the parameters; supports learned read/write mapping over this specific alternative under the five-epoch seed44 shared-offset protocol. Does not prove that64-dimensional per-layer bottlenecks, ReLU or all985,600 projection parameters are individually necessary/minimal; transformation/capacity/optimization change jointly. Calibration and alpha dynamics remain unverified from this excerpt. Ablation B independent-token result not yet supplied; do not infer it from A or assume it completed. No additional experiment launched.

<details>
<summary>Complete user-supplied ablation A output</summary>

```text
========== PathVQA Evaluation ==========
Overall Accuracy: 55.90
Yes/No Accuracy: 89.12
Free-form Accuracy: 22.78
Per Question Type: {'how': 11.6279, 'other': 0.0, 'what': 18.0926, 'when': 0.0, 'where': 57.9462, 'why': 4.7619, 'yes/no': 89.12}
Image-clustered 95% CI: [54.41, 57.27] clusters=832
TTFT: {'count': 6259, 'mean': 0.050185, 'p50': 0.048934, 'p95': 0.056477, 'min': 0.036452, 'max': 0.423827}
TPOT: 0.020707 s/token, 48.292 token/s
Request Latency: {'count': 6259, 'mean': 0.105241, 'p50': 0.089042, 'p95': 0.175882, 'min': 0.061358, 'max': 0.690515}
Predictions: /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix_direct/pathvqa_v1_direct_summary_norm_fixed_5ep_seed44_20260929/eval_validation/epoch_5/pathvqa_predictions.json
Summary: /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix_direct/pathvqa_v1_direct_summary_norm_fixed_5ep_seed44_20260929/eval_validation/epoch_5/pathvqa_summary.json
[PATHVQA_PAIRED_COMPARISON] group=overall n=6259 clusters=832 baseline=59.3386 variant=55.9035 delta=-3.4351 variant_only=245 baseline_only=460 ci={'confidence_level': 0.95, 'lower': -4.2897443186618425, 'upper': -2.5828465737491957, 'iterations': 10000, 'seed': 42, 'image_clusters': 832}
[PATHVQA_PAIRED_COMPARISON] group=yes_no n=3125 clusters=810 baseline=90.8800 variant=89.1200 delta=-1.7600 variant_only=98 baseline_only=153 ci={'confidence_level': 0.95, 'lower': -2.7104807981805163, 'upper': -0.8038361777048676, 'iterations': 10000, 'seed': 42, 'image_clusters': 810}
[PATHVQA_PAIRED_COMPARISON] group=free_form n=3134 clusters=821 baseline=27.8877 variant=22.7824 delta=-5.1053 variant_only=147 baseline_only=307 ci={'confidence_level': 0.95, 'lower': -6.581954810677049, 'upper': -3.6907327575009874, 'iterations': 10000, 'seed': 42, 'image_clusters': 821}
[PATHVQA_PAIRED_COMPARISON] group=what n=2548 clusters=817 baseline=22.0565 variant=18.0926 delta=-3.9639 variant_only=119 baseline_only=220 ci={'confidence_level': 0.95, 'lower': -5.47518025902624, 'upper': -2.4549290372075183, 'iterations': 10000, 'seed': 42, 'image_clusters': 817}
[PATHVQA_PAIRED_COMPARISON] group=where n=409 clusters=408 baseline=72.3716 variant=57.9462 delta=-14.4254 variant_only=22 baseline_only=81 ci={'confidence_level': 0.95, 'lower': -19.024390243902438, 'upper': -9.803921568627452, 'iterations': 10000, 'seed': 42, 'image_clusters': 408}
[PATHVQA_PAIRED_COMPARISON] group=question_type:how n=129 clusters=104 baseline=10.8527 variant=11.6279 delta=+0.7752 variant_only=5 baseline_only=4 ci={'confidence_level': 0.95, 'lower': -4.065040650406504, 'upper': 6.015037593984962, 'iterations': 10000, 'seed': 42, 'image_clusters': 104}
[PATHVQA_PAIRED_COMPARISON] group=question_type:other n=14 clusters=8 baseline=14.2857 variant=0.0000 delta=-14.2857 variant_only=0 baseline_only=2 ci={'confidence_level': 0.95, 'lower': -33.333333333333336, 'upper': 0.0, 'iterations': 10000, 'seed': 42, 'image_clusters': 8}
[PATHVQA_PAIRED_COMPARISON] group=question_type:when n=13 clusters=12 baseline=0.0000 variant=0.0000 delta=+0.0000 variant_only=0 baseline_only=0 ci={'confidence_level': 0.95, 'lower': 0.0, 'upper': 0.0, 'iterations': 10000, 'seed': 42, 'image_clusters': 12}
[PATHVQA_PAIRED_COMPARISON] group=question_type:why n=21 clusters=20 baseline=0.0000 variant=4.7619 delta=+4.7619 variant_only=1 baseline_only=0 ci={'confidence_level': 0.95, 'lower': 0.0, 'upper': 15.0, 'iterations': 10000, 'seed': 42, 'image_clusters': 20}
[PATHVQA_PAIRED_COMPARISON] group=question_type:yes/no n=3125 clusters=810 baseline=90.8800 variant=89.1200 delta=-1.7600 variant_only=98 baseline_only=153 ci={'confidence_level': 0.95, 'lower': -2.7104807981805163, 'upper': -0.8038361777048676, 'iterations': 10000, 'seed': 42, 'image_clusters': 810}
{
  "count": 6259,
  "overall_accuracy": 55.9035,
  "yes_no_accuracy": 89.12,
  "free_form_accuracy": 22.7824,
  "per_answer_type_accuracy": {
    "free-form": 22.7824,
    "yes/no": 89.12
  },
  "per_question_type_accuracy": {
    "how": 11.6279,
    "other": 0.0,
    "what": 18.0926,
    "when": 0.0,
    "where": 57.9462,
    "why": 4.7619,
    "yes/no": 89.12
  },
  "free_form_question_type_macro_accuracy": 15.4048,
  "clustered_bootstrap": {
    "point_estimate": 55.9035,
    "confidence_level": 0.95,
    "lower": 54.41,
    "upper": 57.2657,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
  },
  "backend": "visual-selection-prefix",
  "base_model": "/root/autodl-tmp/model",
  "checkpoint": "/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix_direct/pathvqa_v1_direct_summary_norm_fixed_5ep_seed44_20260929/checkpoints/epoch_5",
  "v0_intervention": "normal",
  "v0_question_mask_policy": "independent_raw_question_ids_no_prefill_write_mapping",
  "question_source_policy": "independent_raw_question_ids_no_prefill_write_mapping",
  "dynamic_prompt_component_checkpoint": null,
  "dynamic_prompt_components": [],
  "data_root": "/root/autodl-tmp/dataset/pathVQA",
  "split": "validation",
  "max_new_tokens": 32,
  "temperature": 0.0,
  "answer_mode": "raw",
  "instruction": "short-answer",
  "partial_evaluation": false,
  "timing": {
    "methodology": {
      "warmup_runs_excluded": 3,
      "ttft": "generate start to first generated-token logits ready",
      "tpot": "token-count-weighted interval between later token logits",
      "request": "model interface call including preprocessing and decoding",
      "timing_methods": {
        "cuda-events-logits-ready-v2": 6259
      }
    },
    "successful_requests": 6259,
    "model_timed_requests": 6259,
    "generated_tokens": 18356,
    "subsequent_tokens": 12097,
    "ttft_seconds": {
      "count": 6259,
      "mean": 0.050185,
      "p50": 0.048934,
      "p95": 0.056477,
      "min": 0.036452,
      "max": 0.423827
    },
    "tpot_per_request_seconds": {
      "count": 6259,
      "mean": 0.020747,
      "p50": 0.020327,
      "p95": 0.021885,
      "min": 0.019391,
      "max": 0.094406
    },
    "tpot_weighted_seconds": 0.020707,
    "decode_tokens_per_second": 48.292,
    "generation_seconds": {
      "count": 6259,
      "mean": 0.090412,
      "p50": 0.070994,
      "p95": 0.159819,
      "min": 0.056041,
      "max": 0.671988
    },
    "request_seconds": {
      "count": 6259,
      "mean": 0.105241,
      "p50": 0.089042,
      "p95": 0.175882,
      "min": 0.061358,
      "max": 0.690515
    },
    "model_generated_tokens_per_second": 32.438,
    "end_to_end_generated_tokens_per_second": 27.867
  }
}[PATHVQA_V1_DIRECT_DONE] output=/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix_direct/pathvqa_v1_direct_summary_norm_fixed_5ep_seed44_20260929 primary_epoch=5 baseline=59.3386 test_evaluation=false other_seeds=false
[DONE] 已完成实验目标: pathvqa_v1_direct_summary_norm_fixed_5ep_seed44
```
</details>

### 2026-09-30 - V1B independent evidence token and RSVQA-LR LoRA results returned

- PathVQA `pathvqa_v1b_evidence_token_norm_fixed_5ep_seed44`, model seed44/data seed42, fixed epoch5 Validation. Controlled change: keep full V1 condition head and 1,864,963 planned parameters; replace shared P20 offset with `[P20; b; native chat]`. Returned Overall57.4533, Yes/No90.0160, Free-form24.9840; question types how10.0775, other14.2857, what20.4082, when7.6923, where60.1467, why4.7619, yes/no90.0160. Image-cluster95%CI[55.9935,58.8549], 2000 iterations, bootstrap seed42,832 images. Output `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix_evidence/pathvqa_v1b_evidence_token_norm_fixed_5ep_seed44_20260929`. Versus original five-epoch V1: Overall-1.8853, Yes/No-0.8640, Free-form-2.9037, where-12.2249; paired CI not returned. Against V1A Overall+1.5498, but this changes both mapping and injection and is not a single-factor attribution. Supports retaining original interface for this configuration; does not establish all independent-token designs inferior. Runtime, actual parameter/init audit, commit and activation diagnostics not returned.
- RSVQA-LR `rsvqa_lr_lora_full_model_attention_r8_b4a8_seed44`, seed44. Current local launcher defines data seed42, three epochs/fixed epoch3 Test, batch4/accumulation8, rank8/alpha16/dropout0.05, LR1e-4, 3% warmup/linear, normalized gradient accumulation, all24 visual attention blocks and36 language attention blocks, expected7,077,888 trainable parameters. These are locally checked configuration, not a returned server train_report. Test Overall87.0552, Average87.7162; rural_urban92.0000,presence91.6074,count74.2789,comp92.9785. Image-cluster95%CI[86.0184,88.0812],10000 iterations,bootstrap seed42,100clusters. Output `/root/autodl-tmp/Qwen3-VL-modify-test/RSVQA/outputs/lora/rsvqa_lr_lora_full_model_attention_r8_b4a8_seed44_20260929`. Versus V1 OA+2.0192, AA+1.6350; type differences0/+0.5076/+5.1578/+0.8746. Count uses interval accuracy. V1 expected1,864,963 parameters is26.3491% of LoRA (73.6509% fewer). V1 five epochs versus LoRA three: not equal training exposure; no paired CI, walltime or memory comparison supplied. Single seed does not support a stability comparison. No claim of V1 accuracy parity or superiority.
- Status correction to prior pending entries: V1B and LoRA b4a8 now have returned results; do not rerun. No GPU operations performed here; no new experiment scheduled.

### 2026-09-30 - PathVQA C-static / C-qmap / C-noVisual completed

All three: model seed44/data seed42, normalized five-epoch training from scratch, fixed epoch5 Validation, original V1 seed44 comparator Overall59.3386/Yes-No90.8800/Free-form27.8877. User-returned paired image-cluster intervals below; planned bootstrap10000/seed42, runtime bootstrap metadata/commit and initialization audits not included in excerpt. No Test or additional seeds. Differences are reported values (rounding may differ from subtraction of displayed scores).

| Experiment suffix (prefix pathvqa_v1_, suffix _norm_fixed_5ep_seed44) | Controlled change | Overall | Yes/No | Free-form | Parameters | Training seconds | Peak GPU GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| c_static | Remove full dynamic branch; keep original P20+Visual18 |56.7343|88.9600|24.6011|69632|10531.2984|23.136|
| c_qmap | Replace question-generated map queries with learned sample-independent queries; keep question-conditioned layer gates and all other branches |58.7314|90.8480|26.7071|1815811|10843.682|23.287|
| c_no_visual | Remove Visual18 only; retain P20 and full dynamic branch |57.9805|90.7200|25.3350|1846531|10443.9421|22.108|

Exact output roots:
- `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_c_static_norm_fixed_5ep_seed44_20260930`
- `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_c_qmap_norm_fixed_5ep_seed44_20260930`
- `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_c_no_visual_norm_fixed_5ep_seed44_20260930`

Question types in order how/other/what/when/where/why/yes-no:
- c_static: 6.9767 / 7.1429 / 20.6436 / 0.0 / 57.4572 / 0.0 / 88.9600
- c_qmap: 10.0775 / 14.2857 / 22.2135 / 0.0 / 62.3472 / 4.7619 / 90.8480
- c_no_visual: 9.3023 / 7.1429 / 20.7221 / 0.0 / 61.6137 / 4.7619 / 90.7200

All paired deltas = ablation minus V1; exclusive counts = ablation-only / V1-only:

| Variant | Group | Delta | 95% CI | Exclusive counts |
|---|---|---:|---|---|
|c_static|overall|-2.6042|[-3.4869,-1.7527]|243/406|
|c_static|yes_no|-1.9200|[-2.9478,-0.9328]|101/161|
|c_static|free_form|-3.2865|[-4.6401,-1.9595]|142/245|
|c_static|what|-1.4129|[-2.8298,0.0000]|120/156|
|c_static|where|-14.9144|[-19.5122,-10.4878]|19/80|
|c_static|how|-3.8760|[-10.3704,1.6670]|3/8|
|c_static|other|-7.1429|[-23.0769,0.0000]|0/1|
|c_static|when|0.0000|[0.0000,0.0000]|0/0|
|c_static|why|0.0000|[0.0000,0.0000]|0/0|
|c_qmap|overall|-0.6071|[-1.4307,0.1939]|281/319|
|c_qmap|yes_no|-0.0320|[-0.9814,0.9300]|114/115|
|c_qmap|free_form|-1.1806|[-2.5160,0.1566]|167/204|
|c_qmap|what|+0.1570|[-1.1712,1.5103]|137/133|
|c_qmap|where|-10.0244|[-14.5985,-5.3922]|26/67|
|c_qmap|how|-0.7752|[-5.5118,3.6041]|3/4|
|c_qmap|other|0.0000|[0.0000,0.0000]|0/0|
|c_qmap|when|0.0000|[0.0000,0.0000]|0/0|
|c_qmap|why|+4.7619|[0.0000,15.0000]|1/0|
|c_no_visual|overall|-1.3580|[-2.1390,-0.5650]|251/336|
|c_no_visual|yes_no|-0.1600|[-1.1034,0.7676]|112/117|
|c_no_visual|free_form|-2.5526|[-3.8052,-1.3447]|139/219|
|c_no_visual|what|-1.3344|[-2.6789,0.0000]|115/149|
|c_no_visual|where|-10.7579|[-14.9510,-6.6015]|20/64|
|c_no_visual|how|-1.5504|[-7.6337,3.4783]|3/5|
|c_no_visual|other|-7.1429|[-23.0769,0.0000]|0/1|
|c_no_visual|when|0.0000|[0.0000,0.0000]|0/0|
|c_no_visual|why|+4.7619|[0.0000,15.0000]|1/0|

`question_type:yes/no` duplicates the respective yes_no row exactly. Interpretation: full dynamic branch and Visual18 removal have negative overall paired intervals; qmap overall/Free-form intervals cross zero, while exploratory where interval is negative (41 net losses there vs38 overall). Learned fixed queries still produce image-dependent maps, and question dependence through layer gating remains. Thus no proof that all question conditioning is unnecessary or that original maps localize correctly. Visual18 removes only18432 parameters (~0.99% of V1) but costs1.3580 OA, mostly Free-form (80 of85 net errors); counts do not establish independently additive module effects. Paired intervals capture evaluation uncertainty, not training-seed variance. No new experiments scheduled; uniform remains deferred.

### 2026-10-01 - PathVQA full-attention LoRA-r2 b1a32 completed

- Experiment `pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44`; PathVQA model seed44/data seed42, normalized from-scratch five epochs, fixed epoch5 Validation. Current local launcher verifies standard rank2/alpha4/dropout0.05,192 targets (visual24 qkv/proj + language36 q/k/v/o), expected1,769,472 trainable parameters, LR1e-4/3% warmup/linear, batch1 accumulation32. Original batch2/accumulation16 run failed OOM and remains a separate failed record. Server train_report/commit/runtime/memory not included in returned excerpt.
- Returned Overall57.1018, Yes/No88.8000, Free-form25.4946; how8.5271,other14.2857,what19.9765,when0.0000,where67.4817,why4.7619,yes/no88.8000. Overall95% image-cluster CI[55.5761,58.5195],2000 iterations,bootstrap seed42,832clusters.
- Output `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1`. User supplied paired-statistics location `paired_vs_v1_5ep.json` under this root, not its contents; file not present in local checkout. No paired significance inferred.
- Against original V1 seed44 five-epoch59.3386/90.8800/27.8877: V1 minus LoRA Overall+2.2368, Yes/No+2.0800, Free-form+2.3931; what+2.0800,where+4.8899. V1 parameters1,864,963 vsLoRA1,769,472 (LoRA5.12% fewer than V1): approximately matched, not identical. Both effective batch32 and five epochs, but V1 usesmicrobatch2/accum16 vsLoRA1/32. Matching effective batch does not prove identical optimization; report microbatch difference. One-seed evidence supports V1 advantage under these tested configurations, not universal LoRA superiority/inferiority, paired significance or multi-seed stability.
- Status: completed, no rerun/new GPU work scheduled. Preserve failed prior run and current independent identity.

### 2026-10-01 - LoRA-r2 paired evidence received (supplement to preceding run)

Correction to preceding pending-statistics status: paired report now received for `pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44` vs `pathvqa_v1_norm_fixed_5ep_seed44`. Original JSON direction is LoRA minus V1. Reversing direction, V1 gain Overall+2.236779038185013, image-cluster95%CI[1.2824060634171783,3.2133069013568267]; Yes/No+2.0800 CI[1.0069225928256764,3.157276310487256]; Free-form+2.393107849393747 CI[0.8326933307855736,3.998762297683275]; what+2.0800627943485104 CI[0.431030261896079,3.7037730354840055]; where+4.889975550122244 CI[0.24509803921568626,9.535452322738386]. Bootstrap image_id10000/seed42; overall6259 questions832clusters. V1-only462 vsLoRA-only322, net140, comprising65 Yes/No and75 Free-form. Primary overall interval supports a positive difference between these fixed checkpoints; subgroups are exploratory, not multiplicity-adjusted confirmatory claims. This does not cover training-seed uncertainty or remove the microbatch difference. No new training proposed. All returned details including evaluation/timing and ancillary question-level McNemar statistics preserved below; clustered intervals are the main evidence.

<details><summary>User-supplied paired report excerpt (verbatim; final outer JSON brace absent in attachment)</summary>

```text
{
  "experiment": "pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44",
  "baseline": "pathvqa_v1_norm_fixed_5ep_seed44",
  "bootstrap": {
    "unit": "image_id",
    "iterations": 10000,
    "seed": 42
  },
  "validation_summary": {
    "count": 6259,
    "overall_accuracy": 57.1018,
    "yes_no_accuracy": 88.8,
    "free_form_accuracy": 25.4946,
    "per_answer_type_accuracy": {
      "free-form": 25.4946,
      "yes/no": 88.8
    },
    "per_question_type_accuracy": {
      "how": 8.5271,
      "other": 14.2857,
      "what": 19.9765,
      "when": 0.0,
      "where": 67.4817,
      "why": 4.7619,
      "yes/no": 88.8
    },
    "free_form_question_type_macro_accuracy": 19.1722,
    "clustered_bootstrap": {
      "point_estimate": 57.1018,
      "confidence_level": 0.95,
      "lower": 55.5761,
      "upper": 58.5195,
      "iterations": 2000,
      "seed": 42,
      "image_clusters": 832
    },
    "backend": "lora",
    "base_model": "/root/autodl-tmp/model",
    "checkpoint": "/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1/checkpoints/epoch_5",
    "v0_intervention": "normal",
    "v0_question_mask_policy": null,
    "question_source_policy": null,
    "dynamic_prompt_component_checkpoint": null,
    "dynamic_prompt_components": [],
    "data_root": "/root/autodl-tmp/dataset/pathVQA",
    "split": "validation",
    "max_new_tokens": 32,
    "temperature": 0.0,
    "answer_mode": "raw",
    "instruction": "short-answer",
    "partial_evaluation": false,
    "timing": {
      "methodology": {
        "warmup_runs_excluded": 3,
        "ttft": "generate start to first generated-token logits ready",
        "tpot": "token-count-weighted interval between later token logits",
        "request": "model interface call including preprocessing and decoding",
        "timing_methods": {
          "cuda-events-logits-ready-v2": 6259
        }
      },
      "successful_requests": 6259,
      "model_timed_requests": 6259,
      "generated_tokens": 17979,
      "subsequent_tokens": 11720,
      "ttft_seconds": {
        "count": 6259,
        "mean": 0.056907,
        "p50": 0.055597,
        "p95": 0.058649,
        "min": 0.047965,
        "max": 0.468231
      },
      "tpot_per_request_seconds": {
        "count": 6259,
        "mean": 0.02987,
        "p50": 0.029573,
        "p95": 0.031485,
        "min": 0.029013,
        "max": 0.033435
      },
      "tpot_weighted_seconds": 0.029841,
      "decode_tokens_per_second": 33.511,
      "generation_seconds": {
        "count": 6259,
        "mean": 0.112971,
        "p50": 0.087671,
        "p95": 0.184068,
        "min": 0.077325,
        "max": 0.540737
      },
      "request_seconds": {
        "count": 6259,
        "mean": 0.127375,
        "p50": 0.104776,
        "p95": 0.202106,
        "min": 0.082484,
        "max": 0.559724
      },
      "model_generated_tokens_per_second": 25.427,
      "end_to_end_generated_tokens_per_second": 22.552
    }
  },
  "groups": {
    "overall": {
      "count": 6259,
      "baseline_accuracy": 59.33855248442243,
      "variant_accuracy": 57.10177344623742,
      "delta": -2.236779038185013,
      "variant_only_correct": 322,
      "baseline_only_correct": 462,
      "mcnemar_exact_p": 6.460871178067552e-07,
      "clustered_paired_delta_ci": {
        "confidence_level": 0.95,
        "lower": -3.2133069013568267,
        "upper": -1.2824060634171783,
        "iterations": 10000,
        "seed": 42,
        "image_clusters": 832
      },
      "question_count": 6259,
      "image_clusters": 832,
      "exploratory": false
    },
    "yes_no": {
      "count": 3125,
      "baseline_accuracy": 90.88,
      "variant_accuracy": 88.8,
      "delta": -2.0799999999999983,
      "variant_only_correct": 117,
      "baseline_only_correct": 182,
      "mcnemar_exact_p": 0.0002035765271176517,
      "clustered_paired_delta_ci": {
        "confidence_level": 0.95,
        "lower": -3.157276310487256,
        "upper": -1.0069225928256764,
        "iterations": 10000,
        "seed": 42,
        "image_clusters": 810
      },
      "question_count": 3125,
      "image_clusters": 810,
      "exploratory": true
    },
    "free_form": {
      "count": 3134,
      "baseline_accuracy": 27.887683471601786,
      "variant_accuracy": 25.49457562220804,
      "delta": -2.393107849393747,
      "variant_only_correct": 205,
      "baseline_only_correct": 280,
      "mcnemar_exact_p": 0.0007622293399067396,
      "clustered_paired_delta_ci": {
        "confidence_level": 0.95,
        "lower": -3.998762297683275,
        "upper": -0.8326933307855736,
        "iterations": 10000,
        "seed": 42,
        "image_clusters": 821
      },
      "question_count": 3134,
      "image_clusters": 821,
      "exploratory": true
    },
    "what": {
      "count": 2548,
      "baseline_accuracy": 22.05651491365777,
      "variant_accuracy": 19.97645211930926,
      "delta": -2.0800627943485104,
      "variant_only_correct": 166,
      "baseline_only_correct": 219,
      "mcnemar_exact_p": 0.007962813205220133,
      "clustered_paired_delta_ci": {
        "confidence_level": 0.95,
        "lower": -3.7037730354840055,
        "upper": -0.431030261896079,
        "iterations": 10000,
        "seed": 42,
        "image_clusters": 817
      },
      "question_count": 2548,
      "image_clusters": 817,
      "exploratory": true
    },
    "where": {
      "count": 409,
      "baseline_accuracy": 72.37163814180929,
      "variant_accuracy": 67.48166259168704,
      "delta": -4.889975550122244,
      "variant_only_correct": 36,
      "baseline_only_correct": 56,
      "mcnemar_exact_p": 0.047011561644854,
      "clustered_paired_delta_ci": {
        "confidence_level": 0.95,
        "lower": -9.535452322738386,
        "upper": -0.24509803921568626,
        "iterations": 10000,
        "seed": 42,
        "image_clusters": 408
      },
      "question_count": 409,
      "image_clusters": 408,
      "exploratory": true
    },
    "question_type:how": {
      "count": 129,
      "baseline_accuracy": 10.852713178294573,
      "variant_accuracy": 8.527131782945736,
      "delta": -2.325581395348838,
      "variant_only_correct": 2,
      "baseline_only_correct": 5,
      "mcnemar_exact_p": 0.453125,
      "clustered_paired_delta_ci": {
        "confidence_level": 0.95,
        "lower": -8.148148148148149,
        "upper": 2.4,
        "iterations": 10000,
        "seed": 42,
        "image_clusters": 104
      },
      "question_count": 129,
      "image_clusters": 104,
      "exploratory": true
    },
    "question_type:other": {
      "count": 14,
      "baseline_accuracy": 14.285714285714286,
      "variant_accuracy": 14.285714285714286,
      "delta": 0.0,
      "variant_only_correct": 0,
      "baseline_only_correct": 0,
      "mcnemar_exact_p": 1.0,
      "clustered_paired_delta_ci": {
        "confidence_level": 0.95,
        "lower": 0.0,
        "upper": 0.0,
        "iterations": 10000,
        "seed": 42,
        "image_clusters": 8
      },
      "question_count": 14,
      "image_clusters": 8,
      "exploratory": true
    },
    "question_type:when": {
      "count": 13,
      "baseline_accuracy": 0.0,
      "variant_accuracy": 0.0,
      "delta": 0.0,
      "variant_only_correct": 0,
      "baseline_only_correct": 0,
      "mcnemar_exact_p": 1.0,
      "clustered_paired_delta_ci": {
        "confidence_level": 0.95,
        "lower": 0.0,
        "upper": 0.0,
        "iterations": 10000,
        "seed": 42,
        "image_clusters": 12
      },
      "question_count": 13,
      "image_clusters": 12,
      "exploratory": true
    },
    "question_type:why": {
      "count": 21,
      "baseline_accuracy": 0.0,
      "variant_accuracy": 4.761904761904762,
      "delta": 4.761904761904762,
      "variant_only_correct": 1,
      "baseline_only_correct": 0,
      "mcnemar_exact_p": 1.0,
      "clustered_paired_delta_ci": {
        "confidence_level": 0.95,
        "lower": 0.0,
        "upper": 15.0,
        "iterations": 10000,
        "seed": 42,
        "image_clusters": 20
      },
      "question_count": 21,
      "image_clusters": 20,
      "exploratory": true
    },
    "question_type:yes/no": {
      "count": 3125,
      "baseline_accuracy": 90.88,
      "variant_accuracy": 88.8,
      "delta": -2.0799999999999983,
      "variant_only_correct": 117,
      "baseline_only_correct": 182,
      "mcnemar_exact_p": 0.0002035765271176517,
      "clustered_paired_delta_ci": {
        "confidence_level": 0.95,
        "lower": -3.157276310487256,
        "upper": -1.0069225928256764,
        "iterations": 10000,
        "seed": 42,
        "image_clusters": 810
      },
      "question_count": 3125,
      "image_clusters": 810,
      "exploratory": true
    }
  }
```
</details>

### 2026-10-01 - Five-task final Test suite completed

Suite `outputs/five_task_test_suite/suite_20261001_134036_879815`, final_status completed. Three PathVQA tasks evaluate existing normalized V1 five-epoch seed44/45/46 checkpoints on Test only (not new training); reuse:false refers to these evaluation outputs. Controlled action is final split evaluation, no architecture change. RSVQA tasks train static Visual18+P20 and original CoCoOp-style (no Visual18/no question conditioning) from scratch, model44/data42, five epochs, batch4/accum8, fixed epoch5 Test, per prior approved plan. Full user-returned identities/paths, per-type scores, costs, commits and paired diagnostics preserved below.

- PathVQA Test V1 OA59.8006/59.1904/58.3718, mean59.1209 +/- sampleSD0.7169, range1.4288. YN90.8685 +/-0.4402, Free-form27.3260 +/-1.0709. These are final Test results; do not replace prior Validation58.8592 +/-0.4299 or mix the two. Per-seed image clusters858. Fixed-checkpoint evaluation costs not supplied separately; reported training seconds are historical checkpoint metadata, not new suite training.
- RSVQA Test static69,632 params OA84.4362/AA85.7665, CoCoOp873,120 params OA86.1455/AA86.9998; existing V1 OA85.0360/AA86.0812, LoRA OA87.0552/AA87.7162. CoCoOp minus V1 OA+1.1096 CI[0.2599480103979204,1.9890104677769072], whereas AA+0.9186 CI[-0.8172027559063635,2.73161491919151]. Static minus V1 OA-0.5998 CI[-1.5195441367589724,0.38988303508947314], AA-0.3147 CI[-1.6059840159429775,1.0916204130303087]. V1 minus LoRA OA-2.0192 CI[-2.9982010793523886,-1.059576169532187], AA-1.6350 CI[-2.9727912457990078,-0.3457192609781513]. Thus no clear V1 overall advantage over static in this seed, CoCoOp has positive overall advantage with fewer params; no claim V1 is a universally superior parameter-performance tradeoff. LoRA has three epochs vs V1 five, report exposure mismatch.
- Exploratory count interval accuracy: V1 exceeds static by3.1897, trails CoCoOp by2.4432 and LoRA by5.1578, all corresponding supplied paired intervals exclude zero. This does not prove a pooling mechanism, correct localization, or cross-seed robustness. CoCoOp vs LoRA not directly paired in supplied output. No post-Test tuning proposed; uniform deferred. Existing main-table protocol audits/electrical validation remain separate work.

<details><summary>Full returned suite report</summary>

```text
[RESULT_ROOT] outputs/five_task_test_suite/suite_20261001_134036_879815

===== pathvqa_v1_5ep_seed44_epoch5_test =====
Output: /root/autodl-tmp/Qwen3-VL-modify-test/outputs/five_task_test_suite/suite_20261001_134036_879815/pathvqa_v1_5ep_seed44_epoch5_test 复用: False
Overall: 59.8006
Yes/No: 91.3742
Free-form: 28.1799
Question Types: {'how': 11.5108, 'other': 27.7778, 'what': 23.0208, 'when': 16.6667, 'where': 67.9814, 'why': 0.0, 'yes/no': 91.3742}
Image-cluster CI: {'point_estimate': 59.8006, 'confidence_level': 0.95, 'lower': 58.4932, 'upper': 61.2312, 'iterations': 2000, 'seed': 42, 'image_clusters': 858}
Parameters: 1864963 epochs: 5
Training seconds: 10863.0715 Peak GiB: 23.294
Training commit: 2957ce297637d65a8dcdb5a075c1528072497590

===== pathvqa_v1_5ep_seed45_epoch5_test =====
Output: /root/autodl-tmp/Qwen3-VL-modify-test/outputs/five_task_test_suite/suite_20261001_134036_879815/pathvqa_v1_5ep_seed45_epoch5_test 复用: False
Overall: 59.1904
Yes/No: 90.6603
Free-form: 27.6735
Question Types: {'how': 13.6691, 'other': 27.7778, 'what': 22.4735, 'when': 0.0, 'where': 66.8213, 'why': 4.5455, 'yes/no': 90.6603}
Image-cluster CI: {'point_estimate': 59.1904, 'confidence_level': 0.95, 'lower': 57.785, 'upper': 60.5836, 'iterations': 2000, 'seed': 42, 'image_clusters': 858}
Parameters: 1864963 epochs: 5
Training seconds: 10667.1862 Peak GiB: 23.294
Training commit: f3b9c3922ec44f3388a43b6fc9cf50d28bf30672

===== pathvqa_v1_5ep_seed46_epoch5_test =====
Output: /root/autodl-tmp/Qwen3-VL-modify-test/outputs/five_task_test_suite/suite_20261001_134036_879815/pathvqa_v1_5ep_seed46_epoch5_test 复用: False
Overall: 58.3718
Yes/No: 90.5711
Free-form: 26.1245
Question Types: {'how': 10.7914, 'other': 27.7778, 'what': 21.3426, 'when': 0.0, 'where': 62.877, 'why': 4.5455, 'yes/no': 90.5711}
Image-cluster CI: {'point_estimate': 58.3718, 'confidence_level': 0.95, 'lower': 57.0134, 'upper': 59.8112, 'iterations': 2000, 'seed': 42, 'image_clusters': 858}
Parameters: 1864963 epochs: 5
Training seconds: 10857.1599 Peak GiB: 23.294
Training commit: 548335ffa98594b478117139c80a5ff128cff8ce

===== rsvqa_static_visual18_p20_norm_fixed_5ep_b4a8_seed44 =====
Output: /root/autodl-tmp/Qwen3-VL-modify-test/outputs/five_task_test_suite/suite_20261001_134036_879815/rsvqa_static_visual18_p20_norm_fixed_5ep_b4a8_seed44 复用: False
Overall: 84.4362
AA: 85.7665
Question Types: {'rural_urban': 93.0, 'presence': 91.5059, 'count': 65.9315, 'comp': 92.6287}
Image-cluster CI: {'iterations': 10000, 'seed': 42, 'clusters': 100, 'lower': 83.3966, 'upper': 85.4632}
Parameters: 69632 epochs: 5
Training seconds: 10417.5445 Peak GiB: 11.949
Training commit: 8e4816c69298f158fb297005787fe87d5f544e37

--- 新基线 vs RSVQA V1 （差值=variant−baseline）---
overall: 85.0360 → 84.4362, delta=-0.5998, CI=[-1.5195441367589724, 0.38988303508947314], 独占正确 variant/baseline=413/473
rural_urban: 92.0000 → 93.0000, delta=+1.0000, CI=[-3.0, 5.0], 独占正确 variant/baseline=3/2
presence: 91.0998 → 91.5059, delta=+0.4061, CI=[-0.601619373531827, 1.5311688887324508], 独占正确 variant/baseline=88/76
count: 69.1211 → 65.9315, delta=-3.1897, CI=[-5.4267790609409134, -0.8532132396220845], 独占正确 variant/baseline=230/324
comp: 92.1039 → 92.6287, delta=+0.5247, CI=[-0.40110554777895985, 1.4646853726128075], 独占正确 variant/baseline=92/71
AA delta=-0.3147, CI=[-1.6059840159429775, 1.0916204130303087]

===== rsvqa_cocoop_style_p20_h160_norm_fixed_5ep_b4a8_seed44 =====
Output: /root/autodl-tmp/Qwen3-VL-modify-test/outputs/five_task_test_suite/suite_20261001_134036_879815/rsvqa_cocoop_style_p20_h160_norm_fixed_5ep_b4a8_seed44 复用: False
Overall: 86.1455
AA: 86.9998
Question Types: {'rural_urban': 92.0, 'presence': 92.0812, 'count': 71.5643, 'comp': 92.3538}
Image-cluster CI: {'iterations': 10000, 'seed': 42, 'clusters': 100, 'lower': 85.053, 'upper': 87.2203}
Parameters: 873120 epochs: 5
Training seconds: 10233.2754 Peak GiB: 11.752
Training commit: 8e4816c69298f158fb297005787fe87d5f544e37

--- 新基线 vs RSVQA V1 （差值=variant−baseline）---
overall: 85.0360 → 86.1455, delta=+1.1096, CI=[0.2599480103979204, 1.9890104677769072], 独占正确 variant/baseline=458/347
rural_urban: 92.0000 → 92.0000, delta=+0.0000, CI=[-6.0, 6.0], 独占正确 variant/baseline=5/5
presence: 91.0998 → 92.0812, delta=+0.9814, CI=[0.0, 2.0770693278726067], 独占正确 variant/baseline=92/63
count: 69.1211 → 71.5643, delta=+2.4432, CI=[0.3443466922241245, 4.533233025896379], 独占正确 variant/baseline=278/206
comp: 92.1039 → 92.3538, delta=+0.2499, CI=[-0.5441537489797639, 1.0283625470601063], 独占正确 variant/baseline=83/73
AA delta=+0.9186, CI=[-0.8172027559063635, 2.73161491919151]

===== PathVQA Test 三seed均值 ± 样本标准差 =====
Overall: [59.8006, 59.1904, 58.3718] → 59.1209 ± 0.7169
Yes/No: [91.3742, 90.6603, 90.5711] → 90.8685 ± 0.4402
Free-form: [28.1799, 27.6735, 26.1245] → 27.3260 ± 1.0709
how: 11.9904 ± 1.4976
other: 27.7778 ± 0.0000
what: 22.2790 ± 0.8558
when: 5.5556 ± 9.6225
where: 65.8932 ± 2.6758
why: 3.0303 ± 2.6243
yes/no: 90.8685 ± 0.4402

--- RSVQA V1 − LoRA （差值=variant−baseline）---
overall: 87.0552 → 85.0360, delta=-2.0192, CI=[-2.9982010793523886, -1.059576169532187], 独占正确 variant/baseline=324/526
rural_urban: 92.0000 → 92.0000, delta=+0.0000, CI=[-4.0, 4.0], 独占正确 variant/baseline=2/2
presence: 91.6074 → 91.0998, delta=-0.5076, CI=[-1.5078861306451405, 0.4399360412964955], 独占正确 variant/baseline=79/94
count: 74.2789 → 69.1211, delta=-5.1578, CI=[-7.332671665187308, -3.0128129514989888], 独占正确 variant/baseline=163/315
comp: 92.9785 → 92.1039, delta=-0.8746, CI=[-1.9254874165698654, 0.2011591810141015], 独占正确 variant/baseline=80/115
AA delta=-1.6350, CI=[-2.9727912457990078, -0.3457192609781513]
预算说明: V1 five epochs versus LoRA three epochs, not equal exposure

[FINAL_STATUS] five_task_suite completed
```
</details>


### 2026-10-08 - Electrical final V1 result and LoRA-r8 protocol supplement

- User clarification: private electrical Full-Attention LoRA-r8 result677/954=70.9643605870% (70.96%) used3 epochs and model seed44. This resolves previously unspecified epoch/seed in the current summary; score and denominator unchanged. Exact LoRA experiment name/output path/normalization audit remain unprovided. Preserve prior records and use this explicit correction.
- Completed final V1 electrical evaluation, user-reported675 correct of954 valid samples, accuracy70.7547169811% (70.75%). User confirms the PathVQA V1 configuration transferred completely without changes or electrical-specific tuning. Associated method budget1,864,963 trainable parameters and five-epoch configuration follow the frozen PathVQA V1 definition; actual electrical train_report/parameter audit and evaluation checkpoint not supplied. Model seed, data-seed attestation, exact experiment name, output path, executing commit, split identity, timing/memory, breakdowns, prediction file and paired CI not supplied. Do not assign prior proposed seed47 as observed, and do not fabricate an experiment name or output path.
- Controlled transfer: frozen normalized five-epoch V1/P20/Visual18/two visual LRs/5-11-17 selection/shared offset, as confirmed by user at configuration level; only dataset changes. Fixed private effective denominator954 consistent with corrected historical electrical scoring; no missing-image automatic credits included in reported count.
- Descriptive exact count comparisons, V1 minus historical methods: vsstatic663/954 +12 correct (+1.2578616352pp), vsCoCoOp671/954 +4 (+0.4192872117pp), vsLoRA677/954 -2 (-0.2096436059pp), vsoldQDPT681/954 -6 (-0.6289308176pp). Near point estimates do not establish statistical equivalence/noninferiority; methods differ in training seed/epochs and complete protocol compatibility is unaudited. No paired significance or stable cross-seed benefit claimed. V1 parameters76.1061% fewer than oldQDPT and73.6509% fewer thanLoRA based on fixed method budgets.
- Status: electrical V1 score now received, replacing pending-score status only. Metadata remains pending; no rerun or new GPU experiment scheduled.


### 2026-10-08 - Explicit electrical seed correction and paper result scope

- User corrects preceding electrical LoRA-r8 seed44 assertion after checking its training CFG: `model_path=/root/autodl-tmp/model`, `work_dir=./runs/lora`, `seed=47`, `max_length=1024`, `data=build_training_data_config()`. Correct electrical LoRA-r8 protocol is3 epochs/model seed47. Its677/954=70.96% remains unchanged. Preceding seed44 entry is superseded, retained as historical correction trail.
- User explicitly confirms electrical final V1 also uses model seed47. V1 result675/954=70.75%, unchanged PathVQA configuration and five-epoch budget unchanged. Seed is no longer pending; exact experiment name/output path/train report and paired predictions remain unprovided. StaticP20 andCoCoOp electrical comparisons are likewise seed47. This resolves the reported model-seed mismatch, but epochs differ across methods and numerical proximity does not prove equivalence.
- Paper scope decision: remove all oldQDPT method results/comparisons/development-history material from paper-facing summary, including PathVQA/SLAKE/electrical tables and retrospective parameter/stability comparisons. Updated EXPERIMENT_SUMMARY_20261008.md is paper-facing and has no oldQDPT rows or history appendix. Primary historical ledger remains intact as provenance, not as material to include in the manuscript. Any future manuscript table should use V1, base, static, CoCoOp andLoRA plus applicable final-method ablations; do not reuse retired method names or scores. No new model execution or experiment scheduled.
# 2026-10-08 - SLAKE original CoCoOp seed44 preparation and read-only historical audit

- New experiment `slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44`: code prepared, **not run**. Frozen original CoCoOp P20/H160, no Visual18/question input, strict 873,120 = 51,200 P20 + 821,920 Meta-Net. Model44/data42, from scratch three epochs, fixed epoch3 full bilingual official Test; batch2/accum16/max_length2048/workers2, LR0.3/3e-4, original AdamW/clip1/bf16/3% warmup/linear. Explicit `model_accepts_loss_kwargs=False`, Accelerate accumulation must be1; no manual division. Independent user-run entry `slake/run_cocoop_style_seed44.sh`, no shutdown/retry/Validation/other seed.
- SSH **CPU-file-only** verification on2026-10-08: exact historical PathVQA run `pathvqa/outputs/cocoop/pathvqa_cocoop_style_p20_h160_seed44_20260909/train_report.json` records experiment without date suffix,873120,P20/H160,LR0.3/0.0003,seed44/data42 and completed epoch3/train runtime5962.3328s. Archived epoch3 `cocoop_prompt_config.json` confirms2560/160/P20,shared image bias,before full chat,no question access. `train.log` confirms same LR,epochs3,WD0,warmup0.03/linear. **Historical runtime versions, run commit, batch/accum/workers override values and loss normalization were not recorded; remain unknown.** Introduction source7b94673 supports requested defaults but is not proof of actual historical runtime/overrides. No full training-protocol equivalence claim.
- Exact SLAKE V1 paired baseline verified: `slake/outputs/visual_selection_prefix/slake_v1_norm_fixed_5ep_seed44_20260928/eval_test/epoch_5`; full Test2094 questions,1582 correct,Overall75.55/CLOSED82.66/OPEN70.83/KVQA55.43/VQA78.49/EN77.29/ZH73.77. Its report confirms five epochs,44/42,originalsplit18,1,864,963 parameters,loss kwargsFalse/Accelerate1,commit327ad6735b60d0830900afc457cd8698189bf2ca; recorded PyTorch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0. CoCoOp3epochs vs V1fiveepochs must remain disclosed.
- Startup binds these explicit directories, validates historical report/log/config and full train/Test image files, independently recomputes saved baseline scoring and checks archived question/reference identity. Outputs are independent timestamp directories under `slake/outputs/cocoop/`, including runtime/config/group counts,epoch checkpoints,logs/stage exits,predictions,summary and10000/seed42 image-cluster paired95%CI (Overall and exploratory OPEN/CLOSED/KVQA/VQA/EN/ZH). Server output `ledger_fragment.md` is returned for immediate Windows-ledger append on result handoff; no server source/ledger writes. No new score exists yet, and no GPU operation was started by the assistant.
- **2026-10-08 execution correction:** `slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44` training completed successfully (924/924, train subprocess exit0, epoch3); the orchestration then failed before Test at `Training subset/checkpoints mismatch`. Exact output `slake/outputs/cocoop/slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_125232_604532`, training commit `6d4ab840a8ae0651229406b76e19eeeb93b6d000`. SSH CPU-only inspection confirmed checkpoints epoch1/2/3 and final all present, saved_epochs=[1,2,3],873120 params,44/42,normalizationFalse/Accelerate1,batch2/accum16,PyTorch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0. Training runtime4407.9755s,loss0.2279439370,peak allocated24050720256 bytes. Root cause: launcher compared raw manifest9835 entries against dataset9834 usable training samples; existing SLAKE loader correctly excludes empty-answer qid1622 (`xmlab281/source.jpg`, English, OPEN/vqa, 'Does the picture contain liver?', answer=''). This is a launcher audit-count error, not missing checkpoints or a training crash. Test has not run; Overall/breakdowns/pairedCI remain unavailable. Original logs/checkpoints preserved. No model/GPU operation or automatic retry was performed by assistant; any evaluation continuation requires user execution. No ledger-only commit.
- **2026-10-08 execution correction:** `slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44` training completed successfully (924/924, train subprocess exit0, epoch3); the orchestration then failed before Test at `Training subset/checkpoints mismatch`. Exact output `slake/outputs/cocoop/slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_125232_604532`, training commit `6d4ab840a8ae0651229406b76e19eeeb93b6d000`. SSH CPU-only inspection confirmed checkpoints epoch1/2/3 and final all present, saved_epochs=[1,2,3],873120 params,44/42,normalizationFalse/Accelerate1,batch2/accum16,PyTorch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0. Training runtime4407.9755s,loss0.2279439370,peak allocated24050720256 bytes. Root cause: launcher compared raw manifest9835 entries against dataset9834 usable training samples; existing SLAKE loader correctly excludes empty-answer qid1622 (`xmlab281/source.jpg`, English, OPEN/vqa, 'Does the picture contain liver?', answer=''). This is a launcher audit-count error, not missing checkpoints or a training crash. Test has not run; Overall/breakdowns/pairedCI remain unavailable. Original logs/checkpoints preserved. No model/GPU operation or automatic retry was performed by assistant; any evaluation continuation requires user execution. No ledger-only commit.


### 2026-10-08 - SLAKE CoCoOp-style seed44 Test Overall returned

- User reports `Overall Accuracy:77.03` for original CoCoOp-style seed44, associated by active task with `slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44`. Intended/previously verified training:3 epochs,873120 parameters,44/42,batch2/accum16,corrected accumulation. Existing verified training root `slake/outputs/cocoop/slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_125232_604532`,commit6d4ab840a8ae0651229406b76e19eeeb93b6d000; this score follows earlier post-training count-audit failure, but actual evaluation root/full summary and completion audit were not returned in this message. Do not infer a new retraining or fabricate Test breakdown/CI.
- Test Overall77.03 (two-decimal displayed precision), other Test scores and paired image-cluster CI unprovided. Against same-seed final V1 Test75.55, point differenceCoCoOp−V1 +1.48pp. CoCoOp3epochs vsV1five remains exposure mismatch. Against V1three-seed mean76.7433 the difference+0.2867 is a single seed versus a mean, not a matched multi-seed method comparison. CoCoOp45/46 not run/reported; no stability conclusion.
- Code-inspected mechanism comparison: both output one sample-conditioned vector broadcast over20 learned static prefix positions. CoCoOp feeds native merger visual-token mean through2560->160->2560 ReLU; V1 usesVisual18, question-context pooling,question-conditioned5/11/17 maps pooling the same final merger values, per-layerLN/2560->64 projections,questionsoftmax gates,concat192/ReLU/192->2560. CoCoOp is a simplified related architecture but not a strict identical-init subset: native value features/LN/query dependence/initializations/learning rates differ. Failure of a more complex auxiliary selector to improve task score is consistent with redundant task conditioning or information loss/optimization costs, not proof of these hypotheses. Corrected V1'sPathVQAC-qmap totalCI crosseszero; independent question selection cannot be described as universally necessary.
- Status: CoCoOp seed44 now has a returned score, overriding earlier no-Test-score statements. Pairing/breakdowns pending; no tuning or new seeds automatically scheduled.


### 2026-10-08 - SLAKE CoCoOp seed44 complete Test summary and evaluation identity

- Supplemental result for `slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44`; this completes the prior partial score entry. Frozen original CoCoOp873120 parameters,3 epochs,model44/data42,b2a16 and verified normalization as earlier training record. Evaluation root `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/cocoop/slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_143843_694315`; predictions `eval_test/epoch_3/slake_predictions.json`,summary `eval_test/epoch_3/slake_summary.json`. Actual loaded checkpoint is the earlier completed training root `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/cocoop/slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_125232_604532/checkpoints/epoch_3`. This is evaluation continuation, not a new training run; preserve original post-training audit failure.
- Official Test metric `slake_vqa_normalized_exact_match`,2094 questions,1613 correct,481 wrong,missing_predictions0/extra_predictions0,partial_evaluationFalse. All-language/no base_types restriction; questions `/root/autodl-tmp/dataset/slake/test.json`,images `/root/autodl-tmp/dataset/slake/imgs`,base model `/root/autodl-tmp/model`,backendcocoop-style,max_new_tokens32,temperature0,raw answers,language-aware-short-answer instruction.
- Returned Test Overall77.03; CLOSED83.85/OPEN72.50; KVQA59.93/VQA79.53; EN78.04/ZH75.99. Against verified V1 seed44 five-epoch2094/1582 correct: CoCoOp has31 net additional correct (+1.4804202483pp exact count; displayed+1.48). Displayed subgroup gains CLOSED+1.19,OPEN+1.67,KVQA+4.50,VQA+1.04,EN+0.75,ZH+2.22pp. All point estimates favor CoCoOp, not an observed binary/open or language tradeoff. KVQA/VQA are question partitions, not clean causal knowledge/vision isolation. No paired exclusive counts or paired/standalone scoreCI supplied; no subgroup significance or cross-seed ranking inferred. CoCoOp45/46 not scheduled here.
- Timing methodology:3 excluded warmups,all2094 usecuda-events-logits-ready-v2. TTFT count2094 mean0.063735/p500.040866/p950.109294/min0.032755/max0.327885s. TPOT per-request count2094 mean0.019797/p500.019373/p950.021923/min0.018724/max0.030253s;weighted0.019765s/token,decode50.595tokens/s. Generation count2094 mean0.098269/p500.079659/p950.166027/min0.051668/max0.349295s; request count2094 mean0.112944/p500.086680/p950.196612/min0.056552/max0.377432s. Returned generated_tokens47612,subsequent_tokens3638,model_generated_tokens_per_second231.379,end_to_end_generated_tokens_per_second201.315. Counting audit note:47612-(2094+3638)=41880=20*2094; reported aggregate generated count is consistent with including all20 prefix tokens/request and must not be used as a clean output-token throughput without source verification. Accuracy counts are separate from timing count issue. No inference speed comparison with V1 made.
- Result interpretation: original simpler image-conditioned prefix baseline performs better than tested V1seed44 in all returned partitions with fewer params and fewer epochs. One-seed result does not establish universal superiority or cause; no Test-driven tuning/retraining proposed. Final paired-statistics file contents remain to be handed back.
# 2026-10-08 - Independent SLAKE V10 weighted-map H160 preparation (not trained)

- Exact planned experiment `slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44`, SLAKE full bilingual Train/Test, model44/data42. Controlled head change: keep original V1 P20/Visual18/code17 S8+Av10/question encoder/QK maps5,11,17/question layer_gate. Sum each block-major group of4 patch probabilities onto the corresponding native merger token, then `a=sum(beta_l*merged_map_l)`, `z=sum(a_j*V_native,j)`, bias-enabled2560->160/ReLU/160->2560 Meta-Net, one shared offset onP20 before full chat. No repeated softmax/divide3, no per-layer Value LN/projector or192->2560 head in final graph. Independent files/method/config/weights/backend; original V1 remains unchanged.
- Exact CPU mock module counts: P20 51200/S8 8192/Av10 10240/question_context345088/maps448896/layer_condition387/meta_net821920 = **1,685,923**. Parent V1 is constructed only to retain exact common initialization, then all value_norms/value_blocks/prefix_output are removed. CPU tests compare28 retained tensors against fresh same-seed V1 and verify RNG unchanged; new head initialized under independent CPU generator state. First Linear uses its regular default init; outputNormal(0,1e-4),zero bias, measured mock std0.0000998816. New head LR1e-4, not CoCoOp3e-4; no pretrained checkpoint initialization.
- Five epochs from scratch,save3/4/5,fixedepoch5 Test only,9834 existing-loader effective Train (empty-answerqid1622 excluded and logged)/2094 Test. Batch2/accum16,max_length2048,workers2,bf16,AdamW(.9,.999)/eps1e-8/WD0/clip1,warmup0.03/linear toepoch5. RatesP20.3/S8 3e-5/Av10 1e-4/all other groups1e-4. Trainer loss kwargsFalse/Accelerate1; no manual division. Startup captures versions,commit,group budget,preclip first-batch gradients/postclip group gradients/Trainer preclip grad_norm in state,three map entropies/layer weights/summary and offset RMS/offset-P20 ratio,training runtime/peak memory and independent epochs. Train-only real-batch/greedy roundtrip/cache/one vision+LLM checks run only under user's GPU launch,restore RNG before training.
- Precisely bound baselines: main CoCoOp eval `slake/outputs/cocoop/slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_143843_694315/eval_test/epoch_3` (77.03,1613/2094),weights explicitly from trainingrun`..._20261008_125232_604532/checkpoints/epoch_3`; reference V1 `slake/outputs/visual_selection_prefix/slake_v1_norm_fixed_5ep_seed44_20260928/eval_test/epoch_5` (75.55,1582/2094). CPU-only binding/recomputed scoring/reference identity checks passed. V10fiveepochs/Visual18 vs CoCoOp3epochs/noVisual18 and different Meta-Net LR/init: do not attribute all differences solely to question maps. Overall and exploratory OPEN/CLOSED/KVQA/VQA/EN/ZH paired img_name-cluster95%CI10000/seed42 will use existing baseline predictions, not regenerate them.
- Checks: local4 NumPy/AST tests+Python compile,remote2 CPU tensor mock tests with GPU completely invisible/in-memory local source only,plusCPU artifact precheck. Precheck path `slake/outputs/v10/prechecks/slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44_20261008_173524_696069` is **not a training result**. Actual experiment output under`slake/outputs/v10/runs/`; entry`slake/run_v10_weighted_map_metanet_seed44.sh`,fail-stop/no retries/no shutdown. No real model loading/GPU run/training/Test performed by assistant. Scores and real training costs currently unavailable; successful/failed result fragments await user handoff for immediate Windows ledger update, not server-source edits or ledger-only commits.

### 2026-10-08 - SLAKE V10 seed44 fixed epoch5 Test completed (user-returned)

- Exact experiment: slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44, SLAKE full bilingual official Test, fixed epoch5 checkpoint. Model seed44/data seed42 and five-epoch from-scratch V1 protocol are defined by the implemented plan/launcher; the user returned completed evaluation and paired comparisons, not the actual train_report or training diagnostic trajectory. This completion supersedes earlier not-trained/not-evaluated preparation status without removing history.
- Controlled head change versus V1: preserve P20, code17 Visual18 S8+Av10, question encoder, code5/11/17 Q/K maps, question-conditioned softmax layer weights and native final merger Values. Map fusion is a=sum_l beta_l*merged_map_l, z=sum_j a_j*V_j, with no resoftmax/divide3. Replace three Value LayerNorms/2560->64 projections/weighted concat/192->2560 output head with one bias-enabled2560->160->ReLU->2560 Meta-Net, shared offset on all20 P20 positions. Common28 initial tensors and total1,685,923 parameters were previously CPU-verified; the actual GPU training report has not been handed back. Relative to V1 1,864,963, implementation budget is179,040 fewer parameters (-9.6001904595%). This is a joint change of head organization, normalization, bottleneck allocation/width and biases, not a single-factor test of64-dimensional overlap or gradient suppression.
- Planned/audited source training configuration: fiveepochs,save3/4/5,model44/data42,batch2/accum16,max_length2048,workers2,bf16,AdamW(.9,.999)/eps1e-8/WD0/clip1,3%warmup/linear across5epochs. RatesP20.3/S8 3e-5/Av10 1e-4/question context/maps/layer gate/Meta-Net1e-4; outputNormal(0,1e-4),zero bias. Trainer loss kwargsFalse/Accelerate1. Local implementation commit57c31e6c18a4ae608f9f9655f6ea55b2dfb36d19; actual executing commit/runtime versions/train loss/runtime/peak memory/per-step activation or gradient records absent from returned attachment, not inferred from local HEAD.
- Returned Test:2094 questions,1632 correct,462 wrong,0 missing/extra,Overall77.94 (exact77.93696275071633 from paired payload). CLOSED84.69/OPEN73.45;KVQA58.80/VQA80.73;EN78.13/ZH77.73. Official language=all,base_types=[],expected_split=test,partial_evaluation=false,max_new_tokens32,temperature0,raw answers,language-aware-short-answer instruction.
- Output root: /root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/v10/runs/slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44_20261008_174753_716357. Checkpoint checkpoints/epoch_5; predictions and summary eval_test/epoch_5/slake_predictions.json and slake_summary.json. Baselines remain explicitly bound to CoCoOp seed44 epoch3 Test77.03 and V1 seed44 epoch5 Test75.55 per preparation record; no baseline rerun or new seed.
- Primary paired results (V10 minus comparator): vsV1 +2.3877745941pp,95%CI[+0.8888733053,+3.8911129095],V10-only135/V1-only85,net50 correct; vsCoCoOp +0.9073543457pp,CI[-0.3791514138,+2.2211720227],100/81,net19. Overall comparison has2094 questions/180 official image clusters. Launcher specifies image img_name-cluster bootstrap10000/seed42; returned intervals and cluster counts are observed, iteration/seed fields are not repeated in payload. All subgroup comparisons below are exploratory.
- Exploratory improvement versus V1: OPEN+2.6232114467pp,CI[+0.7393906926,+4.5342126958],net33 correct;ZH+3.9690222652pp,CI[+1.5136466008,+6.6084379442],net41;EN net9. These are overlapping partitions, not additive explanations of mechanism.
- Timing returned: TTFT mean0.066221/p500.042961/p950.110191s;weightedTPOT0.019881s/token,50.299decode tokens/s;request mean0.116687/p500.088622/p950.203678s. All2094 timed requests,cuda-events-logits-ready-v2,3 excluded warmups. Generated5829/subsequent3735 satisfies5829=2094+3735, unlike the prior CoCoOp prefix-count discrepancy. This arithmetic does not independently validate all timing implementation or support speed comparison across unverified runtime hardware; complete timing data are preserved verbatim below.
- Interpretation: simplifying the retained-map condition head improves this same-seed,five-epoch V1 comparison with a positive overall paired interval and fewer implementation parameters. The result supports the shared Meta-Net direction, not proof of64-dimensional redundancy, blocked gradients, correct localization or multi-seed superiority. CoCoOp is numerically lower but its paired interval includes0; V10 has5epochs/Visual18 vsCoCoOp3epochs/noVisual18 and different LR/init, so no confirmed CoCoOp advantage attributable solely to maps. No further training/evaluation/seed was started or scheduled by the assistant. This task only read existing files and updated local ledgers; no ledger-only commit/push.
| Comparator | Group | N | Images | Delta pp | 95% paired CI | V10-only / comparator-only | Exploratory |
|---|---|---:|---:|---:|---|---:|---|
| v1 | overall | 2094 | 180 | 2.3878 | [0.8889, 3.8911] | 135/85 | False |
| v1 | OPEN | 1258 | 180 | 2.6232 | [0.7394, 4.5342] | 86/53 | True |
| v1 | CLOSED | 836 | 180 | 2.0335 | [-0.1179, 4.1622] | 49/32 | True |
| v1 | kvqa | 267 | 103 | 3.3708 | [-0.7463, 7.8431] | 21/12 | True |
| v1 | vqa | 1827 | 180 | 2.2441 | [0.6622, 3.7879] | 114/73 | True |
| v1 | en | 1061 | 96 | 0.8483 | [-0.8396, 2.6126] | 42/33 | True |
| v1 | zh | 1033 | 96 | 3.9690 | [1.5136, 6.6084] | 93/52 | True |
| cocoop | overall | 2094 | 180 | 0.9074 | [-0.3792, 2.2212] | 100/81 | False |
| cocoop | OPEN | 1258 | 180 | 0.9539 | [-0.6955, 2.5602] | 59/47 | True |
| cocoop | CLOSED | 836 | 180 | 0.8373 | [-1.1436, 2.8674] | 41/34 | True |
| cocoop | kvqa | 267 | 103 | -1.1236 | [-4.9470, 2.7451] | 16/19 | True |
| cocoop | vqa | 1827 | 180 | 1.2042 | [-0.1684, 2.5724] | 84/62 | True |
| cocoop | en | 1061 | 96 | 0.0943 | [-1.5903, 1.7495] | 39/38 | True |
| cocoop | zh | 1033 | 96 | 1.7425 | [-0.2073, 3.7849] | 61/43 | True |

<details>
<summary>Complete user-returned V10 evaluation and comparisons</summary>

~~~~text
========== SLAKE Evaluation ==========
Overall Accuracy: 77.94
Per Answer Type: {'CLOSED': 84.69, 'OPEN': 73.45}
Per Question Type: {'kvqa': 58.8, 'vqa': 80.73}
Per Language: {'en': 78.13, 'zh': 77.73}
TTFT: {'count': 2094, 'mean': 0.066221, 'p50': 0.042961, 'p95': 0.110191, 'min': 0.035977, 'max': 0.304038}
TPOT: 0.019881 s/token, 50.299 token/s
Request Latency: {'count': 2094, 'mean': 0.116687, 'p50': 0.088622, 'p95': 0.203678, 'min': 0.060624, 'max': 0.390968}
Predictions: /root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/v10/runs/slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44_20261008_174753_716357/eval_test/epoch_5/slake_predictions.json
Summary: /root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/v10/runs/slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44_20261008_174753_716357/eval_test/epoch_5/slake_summary.json
[SLAKE_V10_DONE] {"summary": {"metric": "slake_vqa_normalized_exact_match", "total": 2094, "correct": 1632, "wrong": 462, "missing_predictions": 0, "extra_predictions": 0, "extra_prediction_ids": [], "overall_accuracy": 77.94, "per_answer_type_accuracy": {"CLOSED": 84.69, "OPEN": 73.45}, "per_question_type_accuracy": {"kvqa": 58.8, "vqa": 80.73}, "per_language_accuracy": {"en": 78.13, "zh": 77.73}, "backend": "v10-weighted-map", "base_model": "/root/autodl-tmp/model", "checkpoint": "/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/v10/runs/slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44_20261008_174753_716357/checkpoints/epoch_5", "questions": "/root/autodl-tmp/dataset/slake/test.json", "image_root": "/root/autodl-tmp/dataset/slake/imgs", "language": "all", "base_types": [], "expected_split": "test", "max_new_tokens": 32, "temperature": 0.0, "answer_mode": "raw", "instruction": "language-aware-short-answer", "partial_evaluation": false, "timing": {"methodology": {"warmup_runs_excluded": 3, "ttft": "generate start to first generated-token logits ready", "tpot": "token-count-weighted interval between later token logits", "request": "model interface call including preprocessing and decoding", "timing_methods": {"cuda-events-logits-ready-v2": 2094}}, "successful_requests": 2094, "model_timed_requests": 2094, "generated_tokens": 5829, "subsequent_tokens": 3735, "ttft_seconds": {"count": 2094, "mean": 0.066221, "p50": 0.042961, "p95": 0.110191, "min": 0.035977, "max": 0.304038}, "tpot_per_request_seconds": {"count": 2094, "mean": 0.01992, "p50": 0.019658, "p95": 0.021483, "min": 0.019001, "max": 0.030122}, "tpot_weighted_seconds": 0.019881, "decode_tokens_per_second": 50.299, "generation_seconds": {"count": 2094, "mean": 0.101841, "p50": 0.082052, "p95": 0.170684, "min": 0.055436, "max": 0.384401}, "request_seconds": {"count": 2094, "mean": 0.116687, "p50": 0.088622, "p95": 0.203678, "min": 0.060624, "max": 0.390968}, "model_generated_tokens_per_second": 27.333, "end_to_end_generated_tokens_per_second": 23.856}}, "comparisons": {"cocoop": {"overall": {"count": 2094, "image_clusters": 180, "baseline_accuracy": 77.02960840496657, "variant_accuracy": 77.93696275071633, "delta": 0.9073543457497664, "variant_only_correct": 100, "baseline_only_correct": 81, "ci95": [-0.37915141382340184, 2.22117202268431], "exploratory": false}, "OPEN": {"count": 1258, "image_clusters": 180, "baseline_accuracy": 72.49602543720191, "variant_accuracy": 73.44992050874404, "delta": 0.953895071542135, "variant_only_correct": 59, "baseline_only_correct": 47, "ci95": [-0.695531222095913, 2.5602235881522137], "exploratory": true}, "CLOSED": {"count": 836, "image_clusters": 180, "baseline_accuracy": 83.85167464114832, "variant_accuracy": 84.68899521531101, "delta": 0.837320574162689, "variant_only_correct": 41, "baseline_only_correct": 34, "ci95": [-1.1436305310668349, 2.867383512544803], "exploratory": true}, "kvqa": {"count": 267, "image_clusters": 103, "baseline_accuracy": 59.9250936329588, "variant_accuracy": 58.80149812734082, "delta": -1.1235955056179776, "variant_only_correct": 16, "baseline_only_correct": 19, "ci95": [-4.946996466431095, 2.7450980392156863], "exploratory": true}, "vqa": {"count": 1827, "image_clusters": 180, "baseline_accuracy": 79.52928297755884, "variant_accuracy": 80.73344280240832, "delta": 1.2041598248494836, "variant_only_correct": 84, "baseline_only_correct": 62, "ci95": [-0.16844705978840316, 2.5723868875091123], "exploratory": true}, "en": {"count": 1061, "image_clusters": 96, "baseline_accuracy": 78.03958529688973, "variant_accuracy": 78.13383600377003, "delta": 0.09425070688030246, "variant_only_correct": 39, "baseline_only_correct": 38, "ci95": [-1.5902712815715623, 1.7495395948434622], "exploratory": true}, "zh": {"count": 1033, "image_clusters": 96, "baseline_accuracy": 75.99225556631171, "variant_accuracy": 77.73475314617619, "delta": 1.7424975798644766, "variant_only_correct": 61, "baseline_only_correct": 43, "ci95": [-0.20732463970043968, 3.784899237999458], "exploratory": true}}, "v1": {"overall": {"count": 2094, "image_clusters": 180, "baseline_accuracy": 75.54918815663801, "variant_accuracy": 77.93696275071633, "delta": 2.387774594078323, "variant_only_correct": 135, "baseline_only_correct": 85, "ci95": [0.8888733052828424, 3.8911129095047867], "exploratory": false}, "OPEN": {"count": 1258, "image_clusters": 180, "baseline_accuracy": 70.82670906200318, "variant_accuracy": 73.44992050874404, "delta": 2.623211446740868, "variant_only_correct": 86, "baseline_only_correct": 53, "ci95": [0.7393906925505898, 4.534212695795548], "exploratory": true}, "CLOSED": {"count": 836, "image_clusters": 180, "baseline_accuracy": 82.6555023923445, "variant_accuracy": 84.68899521531101, "delta": 2.033492822966508, "variant_only_correct": 49, "baseline_only_correct": 32, "ci95": [-0.1179280089550244, 4.162217628358444], "exploratory": true}, "kvqa": {"count": 267, "image_clusters": 103, "baseline_accuracy": 55.43071161048689, "variant_accuracy": 58.80149812734082, "delta": 3.370786516853933, "variant_only_correct": 21, "baseline_only_correct": 12, "ci95": [-0.746268656716418, 7.8431372549019605], "exploratory": true}, "vqa": {"count": 1827, "image_clusters": 180, "baseline_accuracy": 78.48932676518884, "variant_accuracy": 80.73344280240832, "delta": 2.2441160372194844, "variant_only_correct": 114, "baseline_only_correct": 73, "ci95": [0.662233401724629, 3.7879099895162494], "exploratory": true}, "en": {"count": 1061, "image_clusters": 96, "baseline_accuracy": 77.28557964184732, "variant_accuracy": 78.13383600377003, "delta": 0.8482563619227079, "variant_only_correct": 42, "baseline_only_correct": 33, "ci95": [-0.8395914702189985, 2.6126409565422146], "exploratory": true}, "zh": {"count": 1033, "image_clusters": 96, "baseline_accuracy": 73.76573088092933, "variant_accuracy": 77.73475314617619, "delta": 3.9690222652468634, "variant_only_correct": 93, "baseline_only_correct": 52, "ci95": [1.5136466007899136, 6.608437944244994], "exploratory": true}}}}
~~~~
</details>
## 2026-10-10 最后一试完成：修正版五轮P20 LR0.3→0.1未获收益

实验 `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_p20lr01_norm_fixed_5ep_seed44`，PathVQA model seed44/data seed42，从零五轮，固定epoch5完整Validation6259题/832图；唯一受控改动P20基础LR0.3→0.1，结构、初始化、其他组LR、batch2/accum16、3%warmup/linear五轮、clip1及归一化沿用修正版。train_report共有30初值核验一致；实际参数1691043，commit b081a5819bb89afc8639808a2f4cbac82fbd01de，训练10737.3951秒，全程平均train_loss0.7041064902825084。完整用户原文（包含全部summary、配对、运行审计、成本）保留于 `pathvqa/outputs/cpu_curve_audit_20261009/v10_p20lr01_user_result.txt`。

Overall58.3160、Yes/No90.4320、Free-form26.2923；how8.5271/other7.1429/what21.1538/when0/where66.7482/why0。独立图像簇95%CI[56.87,59.76]（用户显示精度），832簇。TTFT mean .051249秒，TPOT .01938秒/token（51.6token/s），request mean .103625秒；不作跨运行速度归因。

| 对照 | 分组 | delta(pp) | 95%图像簇配对CI | 本次独占/对照独占 |
| --- | --- | ---: | --- | ---: |
| 修正版五轮58.6835 | Overall | -0.3675 | [-1.193577,0.448215] | 301/324 |
| 修正版五轮 | Yes/No | +0.1920 | [-0.734144,1.106844] | 108/102 |
| 修正版五轮 | Free-form | -0.9253 | [-2.314975,0.437774] | 193/222 |
| 修正版五轮 | what | -0.9419 | [-2.383790,0.515479] | 153/177 |
| 修正版五轮 | where | -0.2445 | [-4.634146,3.921569] | 39/40 |
| V1五轮59.3386 | Overall | -1.0225 | [-1.889886,-0.162205] | 314/378 |
| V1五轮 | Yes/No | -0.4480 | [-1.384417,0.454900] | 110/124 |
| V1五轮 | Free-form | -1.5954 | [-3.066143,-0.162537] | 204/254 |
| V1五轮 | what | -0.9027 | [-2.431251,0.625739] | 177/200 |
| V1五轮 | where | -5.6235 | [-9.803922,-1.466993] | 26/49 |

配对10000次/seed42，Overall6259/832，Yes-No3125/810，Free-form3134/821，what2548/817，where409/408；分项探索性。服务器输出根 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_p20lr01_norm_fixed_5ep_seed44_20261009_205616_564163`，预测/summary分别 `eval_validation/epoch_5/pathvqa_predictions.json`及`pathvqa_summary.json`。

结论：P20降至0.1没有明确收益；相对修正版五轮总体和全部分项配对CI均跨零，不证明等效或明确退化。对V1总体配对CI低于零。早期P20尺度线索未转化为这一单变量配置的提升，不支持继续此方向盲调，也不排除其他学习率/调度问题。此前“P20过早塑造前缀”仍为未证实假设。最后一试授权完成，冻结V1论文主方案，保留修正版五轮作探索结果；不追加训练/seed/Test/重试。助手仅CPU读取及记录，无GPU操作，无账本独立commit/push。
## 2026-10-10 LR0.1专用代码清理及跨数据集准备（未运行）

P20 LR0.1既有PathVQA结果58.3160完整记录仍保留；用户要求停止该方向并清理代码，本次仅移除专用train/bash文件和调度分支，不删除任何checkpoint、日志、预测或历史条目，Git可恢复代码。新准备SLAKE→RSVQA-LR V10条件头修正版五轮seed44/data42，实验名分别 `slake_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44` 与 `rsvqa_lr_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44`；固定epoch5完整Test，不跑Validation。参数1691043，完全沿PathVQA五轮修正版基础LR/初始化/batch2累积16/归一化False/clip1/五轮scheduler，只迁移数据和官方评分。代码准备不代表运行完成，分数未知。独立输出，Bash串行失败即停、日志状态先保存后/usr/bin/shutdown，调用失败日志保存。所有GPU用户执行，结果回传后追加精确实验成绩。
## 2026-10-10 V10条件头修正版SLAKE与RSVQA-LR完成：用户回传汇总

两项均为条件头修正版（融合摘要LN、默认Linear初始化、Meta-Net基础LR3e-4）；实验名记录5ep/seed44。按本次用户上下文为既定五轮seed44配置迁移，未回传train_report/执行commit/分组LR或实测参数，不能把本机配置视为远程实测。相同结构参数预算1,691,043，仅参考此前PathVQA实测；P20是否沿用0.3需报告核实，不将本次与p20lr01混同。未提供成本、CI、配对和逐步诊断。本条仅记录成绩，不安排额外训练。

1. `slake_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44`，SLAKE，按既定入口固定epoch5全语言Test（2094题；本次用户未另报count/split元数据）：Overall77.32，CLOSED83.61/OPEN73.13，KVQA62.17/VQA79.53，EN78.04/ZH76.57。用户输出 `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/v10_head_fixed/slake_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261010_002751_59639`。对同seed V1点差+1.77pp，对CoCoOp三轮+0.29pp，对原V10五轮77.94为-0.62pp；不宣称显著性或等效。
2. `rsvqa_lr_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44`，RSVQA-LR，按既定入口固定epoch5 Test（10004题/100图；本次用户未另报count/split元数据）：OA85.4558/AA85.7081，rural_urban89.0/presence91.6751/count70.0034/comp92.1539。用户输出 `/root/autodl-tmp/Qwen3-VL-modify-test/RSVQA/outputs/v10_head_fixed/rsvqa_lr_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261010_002751_59639`。对V1 OA+0.4198pp而AA-0.3731pp；对CoCoOp OA-0.6897pp，对LoRA-r8 OA-1.5994pp。AA为题型平均，OA更高不表示各题型均改善。原版V10 RSVQA未回传，不补造。

汇总文件 `EXPERIMENT_COMPARISON_20261010.md` 保留Test/Validation、版本、epoch、seed及历史协议边界；旧QDPT不进入本次表格。两账本/计划即时补录，无仅账本commit/push、无模型/GPU操作。
## 2026-10-10 PathVQA LoRA-r2 seed44固定五轮正式Test完成

实验 `pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44`，PathVQA，model seed44/data seed42；复用此前已完成且归一化修正的epoch5 adapter，不重训。已有训练配置为全模型attention r2/alpha4、1769472参数、b1a32、五轮；本次仅补官方Test，6719题/858图像簇（与Validation6259题/832图不同）。用户返回评估及DONE记录，执行评估commit/版本和额外审计字段未回传，不推定。

Overall **57.42**、Yes/No **89.50**（题型字段精度89.5003）、Free-form **25.29**；how12.9496/other44.4444/what19.263/when0/where68.2135/why4.5455/yes-no89.5003。独立图像簇95%CI[56.13,58.72]，858簇；本次未提供bootstrap迭代数/seed，不继承其他实验设置。Overall和Free-form仅两位显示精度，不自行推导未舍入分数。

TTFT 6719次，mean/p50/p95/min/max=.057263/.055732/.064752/.048802/.424054秒；TPOT .030592秒/token，32.688token/s；request mean/p50/p95/min/max=.129926/.106899/.201448/.083828/.666448秒。不作未控制硬件环境的速度比较。

服务器评估根 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1/test_epoch5_20261010_095918_1103`，预测 `pathvqa_predictions.json`、汇总 `pathvqa_summary.json`。DONE相对路径与上述一致；权重身份为同运行目录下既有epoch5 adapter，具体checkpoint完整路径本次未另提供。

与已有同seed V1五轮Test59.8006相比，按显示精度LoRA-r2约低2.38pp；Test配对CI/独占正确数尚未提供，不能复用Validation配对CI或据独立CI判断显著性。结果为单seed近等参数对照，非多seed结论；V1 b2a16与r2 b1a32均有效batch32，须披露microbatch差异。本次补Test计划已完成，结果同步两账本与汇总；不自动补seed、推理、配对、重训。助手仅CPU文件读取/记录，无GPU操作，无仅账本commit/push。
## 2026-10-10 电气未训练基座、SLAKE LoRA-r2、电气LoRA-r2回传

### 电力电气未训练Qwen3-VL

用户报告55.974分、534正确；沿用该电气数据集954有效样本口径可算534/954=55.9748427673%，与显示数一致。未提供具体评估目录、报告、划分审计/评分器版本或运行身份；不推定未报告元数据。零训练参数/无训练seed。记录为电气基座补评完成（按用户口径），原始显示55.974保留。

### SLAKE全attention LoRA-r2五轮seed44 Test

实验 `slake_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44`；DONE明确fixed_epoch=5/split=test/auto_shutdown=false，2094题。按已准备训练策略model44/data42、r2/alpha4、b1a32、归一化修正、五轮，参数预算1769472；本次未回传train_report或实测参数/成本/commit，不将预算视为新实测。

Overall80.80；CLOSED86.36/OPEN77.11；KVQA68.54/VQA82.59；EN81.43/ZH80.15。TTFT mean/p50/p95/min/max .077956/.053557/.121334/.050037/.439764秒，2094次；TPOT .031103秒/token、32.151token/s；request mean/p50/p95/min/max .151688/.123038/.271338/.085715/.549398秒。未回传独立或配对CI，不补造。

输出根 `/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/lora/slake_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261010_101607_1852`，预测 `eval_test/epoch_5/slake_predictions.json`、summary `eval_test/epoch_5/slake_summary.json`。相对同seed V1 Test75.55点差+5.25pp，相对CoCoOp三轮77.03 +3.77pp，相对LoRA-r8三轮81.95 -1.15pp；单seed/三轮五轮预算不同，不认定统计显著或等效。

### 电力电气LoRA-r2：截图核实完成，纠正抄录

2026-10-10用户明确确认先前为抄录错误并要求移除错误数值；以终端截图核实：总972、实际954、跳过18、正确665、错误289、正则提取失败0、百分制分数69.71。665+289=954；665/954=69.7064989518%，与69.71一致，无评分口径冲突。总耗时1714.7秒、平均每题1.8秒。截图来源 `C:/Users/11473/AppData/Local/Temp/codex-clipboard-aea0f0cb-3765-4ed9-8413-93146c570e1f.png`。错误计数及由其推导的比例已按用户要求移除，本段为显式更正记录。精确实验名/epoch/seed/训练报告/输出路径仍未提供，不继承其他电气实验seed47或轮数。与V1 675正确相比少10题、低1.048218pp，暂无配对统计。

两账本/比较表/计划已更新；助手仅CPU读取记录，不执行GPU或追加训练，不做仅账本commit/push。SLAKE-r2 Test及电气基座待办已完成，电气r2评分一致性已由截图确认；RSVQA-r2仍无本次结果。
## 2026-10-10 SLAKE未训练基座完整中英Test（替换英文单独记录）

用户要求删除不完整的英文单独记录，以本次完整中英Test结果替换；本段为显式更新。未训练基座，训练轮数0、无训练seed、可训练参数0；本次2094题，按用户上下文为SLAKE官方全语言Test。原英文结果已并入EN分项，不再作为单独实验成绩。

Overall45.46；CLOSED56.10/OPEN38.39；KVQA34.83/VQA47.02；EN53.91/ZH36.79。TTFT2094次，mean/p50/p95/min/max=.064479/.040970/.110596/.036013/.606166秒；TPOT=.022408秒/token、44.627token/s；request mean/p50/p95/min/max=.132864/.093777/.236998/.062227/.829027秒。以上为用户显示精度，不推导未舍入成绩或正确总数。本次精确实验名、输出路径、运行日期、完整summary元数据/模型版本/hash、CI、生成配置未提供，不继承旧英文运行的其他元数据为当前已核实。

完整基座Test分数可纳入全语言表，SLAKE未训练基座评估待办已完成；产物身份待补，不自动追加GPU操作。与V1/CoCoOp/LoRA差值仅为点估计，未有新配对统计。两账本/比较表/计划同步替换英文不完整记录，无账本独立commit/push。
## 2026-10-10 SSH只读补齐PathVQA四条正式Test分项；RSVQA纯P20未找到

通过45783端口CPU只读核对，四份summary均split=test、6719题；未运行任何模型/GPU命令。精确分项如下（百分比，保持原summary精度）：

| 方法 | Overall | Yes/No | Free-form | how | what | when | where | why | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 34.7671 | 67.3409 | 2.1448 | 2.1583 | 1.3499 | 0 | 7.4246 | 0 | 0 |
| Static P20 seed44 | 55.8268 | 90.3331 | 21.2690 | 7.9137 | 16.4903 | 0 | 57.3086 | 0 | 22.2222 |
| CoCoOp-style seed44 | 57.7467 | 90.0952 | 25.3500 | 10.7914 | 21.2331 | 0 | 57.5406 | 4.5455 | 27.7778 |
| LoRA-r8 seed44 | 59.6815 | 91.6121 | 27.7033 | 10.7914 | 21.7074 | 0 | 72.1578 | 4.5455 | 44.4444 |

服务器项目根/root/autodl-tmp/Qwen3-VL-modify-test；源文件依次pathvqa/outputs/base/pathvqa_base_20260826/pathvqa_summary.json；pathvqa/outputs/prompt_tuning/pathvqa_prompt_tuning_len20_seed44_20260827/eval_test/epoch_3/pathvqa_summary.json；pathvqa/outputs/cocoop/pathvqa_cocoop_style_p20_h160_seed44_20260909/eval_test/epoch_3/pathvqa_summary.json；pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r8_seed44_20260830/eval_test/epoch_3/pathvqa_summary.json。后3份绑定各自epoch3 checkpoint，base checkpoint null；不改变此前总体或训练协议记录。

RSVQA-LR：递归检查当前项目内全部rsvqa_summary.json及路径含rsvqa的train_report.json，没有找到seed44纯P20/51200参数的完成报告或Test summary。已知84.4362 OA/85.7665 AA确认为rsvqa_static_visual18_p20_norm_fixed_5ep_b4a8_seed44，train_report method=visual_selection_prefix_c_static、69632参数、visual_prompt_mode=c_static，不能替代纯P20。对应目录outputs/five_task_test_suite/suite_20261001_134036_879815/rsvqa_static_visual18_p20_norm_fixed_5ep_b4a8_seed44/。纯P20 Overall/AA/四类成绩仍缺失，不据此推断其他位置或已删除产物不存在，不补跑实验；本次只读取/记录，账本改动留待相关代码提交。
## 2026-10-12 RSVQA-LR LoRA-r2五轮seed44完成（用户回传）

实验 `rsvqa_lr_lora_full_model_attention_r2_norm_fixed_5ep_b4a8_seed44`，用户RESULT_ROOT `RSVQA/outputs/lora/rsvqa_lr_lora_full_model_attention_r2_norm_fixed_5ep_b4a8_seed44_20261010_150020_9726`（服务器项目相对路径）。按已准备且用户调整的配置：RSVQA-LR model seed44/data42、全模型attention r2/alpha4、五轮、b4a8、固定epoch5官方Test；本次未回传完整summary/train_report，实际参数/版本/commit/训练成本及count/split审计未提供，不把入口预算1769472视为本次新实测。

用户成绩Overall86.9252、Average Accuracy87.378；rural_urban91.0、presence91.3706、count74.3129、comp92.8286；CI: None。AA按原始显示精度保留，不补造置信区间、配对统计或正确数；既定RSVQA协议为Test10004题/100图、count区间评分，回传未重复给出count字段。预测/summary精确文件路径未提供，只绑定用户RESULT_ROOT。

对既有V1（OA85.0360/AA86.0812）点差OA+1.8892pp/AA+1.2968pp，count+5.1918pp；对LoRA-r8三轮（87.0552/87.7162）点差OA-0.1300/AA-0.3382；对CoCoOp五轮（86.1455/86.9998）OA+0.7797/AA+0.3782；对修正版V10（85.4558/85.7081）OA+1.4694/AA+1.6699。未有配对CI，不认定统计显著、r2/r8等效或多seed结论。

结论：RSVQA近等参数LoRA-r2点估计高于V1，且同为五轮/b4a8，不能用r8更高参数预算解释所有差距。结合SLAKE-r2已有80.80，V1相对近等参数LoRA的优势必须限定在已观察到的PathVQA与电气结果，不能宣称跨领域普遍优势。机制原因未由成绩确定，不推定地图失败、知识不足或计数模块特定缺陷。RSVQA-r2待办已完成；剩余PathVQA-r2多seed/C-qmap重做仍可选，未启动GPU或新实验，无仅账本commit/push。
## 2026-10-12 RSVQA纯静态P20基线修正准备（未运行）

用户指出原“静态”基线包含Visual18并非纯P20；原rsvqa_static_visual18_p20_norm_fixed_5ep_b4a8_seed44的69632参数、OA84.4362/AA85.7665仍作为Visual18+P20结果保留，不能改名冒充纯P20。新增 `rsvqa_lr_static_p20_norm_fixed_5ep_b4a8_seed44`，仅LLM20个前置静态Prompt/51200参数、ViT无可训练Prompt/无动态分支，从零seed44/data42、五轮、b4a8、LR.3及已修正累积归一化，固定epoch5官方完整Test；其他策略保持，分数尚未知。代码准备后用户亲自执行，独立产物，不覆盖任何历史。
## 2026-10-13 LoRA配置公平性与SLAKE固定60题审查（只读CPU完成）

用户授权SSH11254读取现有产物并在独立分析目录写结果；不加载模型、不导入Torch/CUDA、不看GPU状态、不编辑服务器源码、不pull当前运行中的checkout。Windows分析脚本通过stdin送远程标准库执行；本地Pillow制作接触表并逐例查看60题原图，报告/JSON/图同步两端。服务器产物 `/root/autodl-tmp/Qwen3-VL-modify-test/outputs/cpu_lora_slake_audit_20261013_v2`，本机 `pathvqa/outputs/cpu_lora_slake_audit_20261013/cpu_lora_slake_audit_20261013_v2/`；核心文件lora_configuration_report.md、lora_configuration_audit.json、archived_training_args_opcode_evidence.json、slake_error_analysis_report.md、slake_review_table.md、slake_review_60.json、six_representative_cases.md、抽样/配对JSON与原图/6张接触表。首次CPU脚本调用评分器参数顺序错误，在身份断言处停止（目录无有效诊断结论），修正后v2通过全部身份/评分核验，原训练/预测未动。

实际LoRA核验5项（全部seed44/data42）：PathVQA r2完成目录20261001_1（5轮b1a32）、PathVQA r8 20260830（3轮b1a32）、SLAKE r2 20261010_101607_1852（5轮b1a32）、RSVQA r2 20261010_150020_9726（5轮b4a8）、RSVQA r8 20260929（3轮b4a8）。对应train_report、adapter_config和safetensors仅JSON头交叉核实：24视觉层qkv/proj共48，36语言层q/k/v/o共144，总192目标；adapter中6项是匹配后缀不是实际模块数。r2/alpha4/1769472参数，r8/alpha16/7077888参数，dropout.05/无rsLoRA/无DoRA；LR1e-4、AdamW fused/betas.9,.999/eps1e-8/weight_decay0、clip1/3%warmup/linear。旧r8优化器字段由保存training_args.bin的pickle字节码核实，不执行pickle、不导入模型。PathVQA旧r8归一化历史仍未知；其它四项修正False有报告/日志依据。完整路径/版本/来源hash、固定checkpoint/Test划分及Hyperparameter选择边界在配置报告。

公平性：V1均1864963参数/五轮，PathVQA和SLAKE b2a16、RSVQA b4a8；r2少5.12%是近似等参，不是等参；PathVQA/SLAKE microbatch不同；r8约3.80倍参数且三轮，不能声称等训练预算。r2秩来自参数预算匹配，不是验证搜索最优；alpha/r2和LR继承既有配置，没有精确文献推荐或系统LR/dropout/alpha扫描证据。PathVQA b2a16 r2目录20260930_1在837步OOM，b1a32另有bf16设备错误20260930，其余未完成目录不统称OOM。历史电气rank8/16/32一轮候选存在，但实际r8仅144语言目标/5898240参数，69.92的日志不等于论文70.96参照，不能错绑。用户确认电气r2和SLAKE-r8可能在另一实例、暂跳过；电气r2 seed/epoch/路径，电气r8论文精确产物及SLAKE-r8实际81.95产物均待补，不用默认值代填。

SLAKE配对：精确V1根slake/outputs/visual_selection_prefix/slake_v1_norm_fixed_5ep_seed44_20260928，r2根slake/outputs/lora/slake_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261010_101607_1852；各eval_test/epoch_5，2094题/180图；ID、原问题/图像、参考及存档comparisons逐条吻合，复用现有标准库评分重算75.55/80.80一致。

| 分组 | n | V1% | r2% | r2独占 | V1独占 | 共同错误 |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 2094 | 75.5492 | 80.8023 | 171 | 61 | 341 |
| KVQA | 267 | 55.4307 | 68.5393 | 41 | 6 | 78 |
| VQA | 1827 | 78.4893 | 82.5944 | 130 | 55 | 263 |
| OPEN | 1258 | 70.8267 | 77.1065 | 116 | 37 | 251 |
| CLOSED | 836 | 82.6555 | 86.3636 | 55 | 24 | 90 |
| EN | 1061 | 77.2856 | 81.4326 | 75 | 31 | 166 |
| ZH | 1033 | 73.7657 | 80.1549 | 96 | 30 | 175 |

共同正确1521，净增110=5.2531pp。固定random seed42抽r2独占40/V1独占20；8个question_type×answer_type×language组合均覆盖，分层最低1后按最大比例缺额分配，配额/ID/原图均保存。逐例读图审阅（助手，非临床专家/双人标注，无额外LLM裁判）：视觉/属性/定位39，医学功能关联16，表达/语言/粒度27，题目/标注疑义27；多标签重叠，49例保留不确定。r2独占40中24/11/18/16、32不确定；V1独占20中15/5/9/11、17不确定。不是总体错误率或临床正确性审计。

说明性6例qid13892/13372（跨词形/中英同义的双向失分）、13549/12830（功能与列表粒度双方向）、12900（直肠Bottom/Center定位分歧）、12162（图像可见胸部结构但参考Abdomen、r2 Chest，标注疑义）。60题原问题/参考/预测/频次/原图及判断依据完整留存；医学诊断、症状、治疗不凭单图裁定，KVQA标签不等于知识错误原因。结论：r2收益涵盖KVQA与VQA，一部分分歧可由表达/评分约定解释，另有细粒度内容差异但不可据此定模型机制；不修改标签/评分、不补训练。账本及分析代码保持本地，留待相关代码提交，不做仅账本提交。
## 2026-10-13 V1 Image-only selection：固定epoch5 Validation完成

用户回传完整运行成功。实验 `pathvqa_v1_image_only_selection_norm_fixed_5ep_seed44`，PathVQA model44/data42，从零五轮，固定epoch5 Validation6259题/832图；同时移除地图Query及层门控的问题信息：3×128共享Query克隆父V1 query_heads.bias，3个全局logits克隆layer_gate.bias，删除问题编码器；保留Visual18/P20、Key、三层地图合并、共同Value及完整三套LN/64投影/192拼接输出头。实现预算1470339且启动强制核验；用户本次摘要未附train_report/初始化与换问题预检JSON，不另编造实际执行commit、成本或审计数字（实现commit2e9e781不等于已核实运行commit）。训练协议沿用完整V1 b2a16/五轮/归一化False、原分组LR/clip1/warmup.03/linear。无Test或额外seed。

精确Overall57.7728、Yes-No89.6000、FF26.0370；how9.3023/other14.2857/what21.3501/when0/where63.0807/why0。独立image-cluster95%CI[56.28,59.12]为用户显示精度，832簇，不用独立CI相减替代配对。服务器根 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_image_only_selection_norm_fixed_5ep_seed44_20261013_110855_1161`；预测/summary为eval_validation/epoch_5/pathvqa_predictions.json及pathvqa_summary.json，配对为paired_vs_v1.json和paired_vs_c_qmap.json。

| 对照 | 分组 | 对照% | Image-only% | delta pp | 95%图像簇配对CI | 本次独占/对照独占 | n/图像簇 |
|---|---|---:|---:|---:|---|---:|---:|
| V1 | Overall | 59.3386 | 57.7728 | -1.5657 | [-2.4045620006375388,-0.7351482808861248] | 268/366 | 6259/832 |
| V1 | Yes-No | 90.8800 | 89.6000 | -1.2800 | [-2.3007297529664537,-0.2598077849120133] | 98/138 | 3125/810 |
| V1 | FF | 27.8877 | 26.0370 | -1.8507 | [-3.151408647374565,-0.5822498968308765] | 170/228 | 3134/821 |
| V1 | what | 22.0565 | 21.3501 | -0.7064 | [-2.079170293436176,0.7224376576969865] | 149/167 | 2548/817 |
| V1 | where | 72.3716 | 63.0807 | -9.2910 | [-13.235294117647058,-5.378973105134475] | 17/55 | 409/408 |
| C-qmap | Overall | 58.7314 | 57.7728 | -0.9586 | [-1.8152512590656693,-0.12579920051422747] | 314/374 | 6259/832 |
| C-qmap | Yes-No | 90.8480 | 89.6000 | -1.2480 | [-2.304018437900128,-0.19125186113043668] | 125/164 | 3125/810 |
| C-qmap | FF | 26.7071 | 26.0370 | -0.6701 | [-1.963902407912649,0.6093747555499928] | 189/210 | 3134/821 |
| C-qmap | what | 22.2135 | 21.3501 | -0.8634 | [-2.1328305197035875,0.36662123199210916] | 135/157 | 2548/817 |
| C-qmap | where | 62.3472 | 63.0807 | +0.7335 | [-4.166666666666667,5.392156862745098] | 52/49 | 409/408 |

全部配对bootstrap图像簇10000次/seed42，子组探索性，未作多重检验校正。TTFT count6259/mean.051283/p50.051016/p95.053664/min.03618/max.345323秒；TPOT .019781秒/token、50.554token/s；请求mean.103168/p50.090013/p95.150068/min.060944/max.490007秒。训练时间、显存、实际库版本未回传，不填。

解释：Image-only相对完整V1净少98正确，相对C-qmap净少60；两个总体配对区间均负，支持在此固定seed/预算下保留问题信息的动态条件分支有收益。C-qmap仍有问题→层门控，而Image-only连该路径及编码器也删除，后者增加损失主要计数来自Yes-No（39/60），不是where进一步下降（where点差+0.7335且区间跨零）。完整V1的where高于两种固定Query模型，是问题引导选择的探索性证据，不能宣称地图定位正确或每层有独立贡献。删分支同时改变容量/训练参数量，不能将差异全部归因纯信息来源；单seed不证明稳定性或跨领域结论。按授权完成即停止，不追加训练/Test/seed；本次仅CPU记录，不做仅账本提交。
## 2026-10-14 V20更深三层：固定epoch5 Validation负结果

用户回传实验 `pathvqa_v20_deeper_three_l7_15_23_norm_fixed_5ep_seed44` 已完成。PathVQA model44/data42，从零五轮固定epoch5完整Validation6259题/832图；唯一设计改动为V1读取代码5/11/17→7/15/23（自然8/16/24），Visual18仍17，三分支读写、参数预算1864963、初值与原分组LR/b2a16/累积归一化/clip1/warmup.03/linear沿用V1。用户本次未回传train_report、初值/梯度/缓存审计和成本字段，实际执行commit及这些数值待补，不用实现commit替代运行commit。

Overall57.8846、Yes-No90.8160、Free-form25.0479；how6.9767/other7.1429/what20.8399/when0/where59.4132/why4.7619。独立图像簇95%CI[56.46,59.25]为用户显示精度，832簇。

| 分组 | V1% | V20% | delta pp | 95%图像簇配对CI | V20独占/V1独占 | n/图像簇 |
|---|---:|---:|---:|---|---:|---:|
| Overall | 59.3386 | 57.8846 | -1.4539 | [-2.276674566234493,-0.6460072570671993] | 271/362 | 6259/832 |
| Yes-No | 90.8800 | 90.8160 | -0.0640 | [-0.9810717050909049,0.8501354717957463] | 107/109 | 3125/810 |
| Free-form | 27.8877 | 25.0479 | -2.8398 | [-4.183897785539588,-1.5068826689225776] | 164/253 | 3134/821 |
| what | 22.0565 | 20.8399 | -1.2166 | [-2.624389202818738,0.153674756256174] | 145/176 | 2548/817 |
| where | 72.3716 | 59.4132 | -12.9584 | [-17.27599252269895,-8.57843137254902] | 17/70 | 409/408 |

配对图像簇10000次/seed42；总体为主要比较，子组探索性，未校正多重比较。TTFT6259次mean.051760/p50.051369/p95.055286/min.036482/max.336015秒；TPOT.019920秒/token、50.2token/s；请求mean.105564/p50.091286/p95.168296/min.061367/max.413570秒。不由这次计时推断速度改善。

服务器根 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v20/pathvqa_v20_deeper_three_l7_15_23_norm_fixed_5ep_seed44_20261013_170205_10331`，预测/summary为eval_validation/epoch_5/pathvqa_predictions.json和pathvqa_summary.json，配对paired_vs_v1.json。无Test、额外seed、重试或关机。

解释：净少91正确，89来自Free-form、2来自Yes-No；where净少53，占开放回答净损失约59.6%。支持在当前固定seed/结构/预算下整体改成7/15/23不优于5/11/17，不支持“更深一定更好”。同时移动三处读取点，不能独立归因为浅层缺失、最后层冗余或某个层无效；未检验仅加最后层/四层，不把本次负结果外推过去。参数预算不变，不能用参数增加解释；未有固定样本地图证据，不证明定位机制失效。V20继续只作探索结果，保留V1主版本；完成即停，不自动追加实验。两账本/计划本机更新，无仅账本提交。

## 2026-10-14 V20更深三层：固定epoch5 Validation负结果

用户回传实验 `pathvqa_v20_deeper_three_l7_15_23_norm_fixed_5ep_seed44` 已完成。PathVQA model44/data42，从零五轮固定epoch5完整Validation6259题/832图；唯一设计改动为V1读取代码5/11/17→7/15/23（自然8/16/24），Visual18仍17，三分支读写、参数预算1864963、初值与原分组LR/b2a16/累积归一化/clip1/warmup.03/linear沿用V1。用户本次未回传train_report、初值/梯度/缓存审计和成本字段，实际执行commit及这些数值待补，不用实现commit替代运行commit。

Overall57.8846、Yes-No90.8160、Free-form25.0479；how6.9767/other7.1429/what20.8399/when0/where59.4132/why4.7619。独立图像簇95%CI[56.46,59.25]为用户显示精度，832簇。

| 分组 | V1% | V20% | delta pp | 95%图像簇配对CI | V20独占/V1独占 | n/图像簇 |
|---|---:|---:|---:|---|---:|---:|
| Overall | 59.3386 | 57.8846 | -1.4539 | [-2.276674566234493,-0.6460072570671993] | 271/362 | 6259/832 |
| Yes-No | 90.8800 | 90.8160 | -0.0640 | [-0.9810717050909049,0.8501354717957463] | 107/109 | 3125/810 |
| Free-form | 27.8877 | 25.0479 | -2.8398 | [-4.183897785539588,-1.5068826689225776] | 164/253 | 3134/821 |
| what | 22.0565 | 20.8399 | -1.2166 | [-2.624389202818738,0.153674756256174] | 145/176 | 2548/817 |
| where | 72.3716 | 59.4132 | -12.9584 | [-17.27599252269895,-8.57843137254902] | 17/70 | 409/408 |

配对图像簇10000次/seed42；总体为主要比较，子组探索性，未校正多重比较。TTFT6259次mean.051760/p50.051369/p95.055286/min.036482/max.336015秒；TPOT.019920秒/token、50.2token/s；请求mean.105564/p50.091286/p95.168296/min.061367/max.413570秒。不由这次计时推断速度改善。

服务器根 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v20/pathvqa_v20_deeper_three_l7_15_23_norm_fixed_5ep_seed44_20261013_170205_10331`，预测/summary为eval_validation/epoch_5/pathvqa_predictions.json和pathvqa_summary.json，配对paired_vs_v1.json。无Test、额外seed、重试或关机。

解释：净少91正确，89来自Free-form、2来自Yes-No；where净少53，占开放回答净损失约59.6%。支持在当前固定seed/结构/预算下整体改成7/15/23不优于5/11/17，不支持“更深一定更好”。同时移动三处读取点，不能独立归因为浅层缺失、最后层冗余或某个层无效；未检验仅加最后层/四层，不把本次负结果外推过去。参数预算不变，不能用参数增加解释；未有固定样本地图证据，不证明定位机制失效。V20继续只作探索结果，保留V1主版本；完成即停，不自动追加实验。两账本/计划本机更新，无仅账本提交。


## 2026-10-14 原V1读写头学习率探索：代码准备，无新成绩

实验pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed44，PathVQA model44/data42，从零五轮，固定epoch5 Validation。唯一训练配置变更：三套value_blocks与prefix_output含bias基础LR1e-4→3e-4；Value LN、layer_gate、maps与问题编码仍1e-4，P20 .3/S8 3e-5/Av10 1e-4。原V1层5/11/17、结构/初始化/1864963参数/batch2accum16/归一化False/3%warmup线性五轮/clip1/监督不变。不把V10的LN＋默认初始化＋LR组合收益归因于LR。独立output pathvqa/outputs/visual_selection_prefix/<experiment>_<timestamp>_<pid>；固定与原V1五轮seed44目录20260926_2/59.3386配对10000次seed42，分项探索性。保存3/4/5及原诊断，新增每组实际LR及裁剪后梯度。启动入口pathvqa/run_v1_read_write_lr3e4_seed44.sh，用户亲自执行GPU；失败即停，不自动重试/关机/Test/其他seed。实际分数、成本、运行commit和预检实测尚未知，结果回传后立即追加。

## 2026-10-14 PathVQA读写LR探索：用户回报58.88；SLAKE迁移准备

PathVQA实验pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed44，model44/data42、从零五轮固定epoch5 Validation，用户回报Overall约58.88；相对同seed原V1 Validation59.3386约-0.46pp，不能与正式Test59.8006混比。其余分项、精确分数、配对CI、实际输出路径/commit/成本未回传，明确待补；不以点差宣称显著退化。

新准备slake_v1_read_write_lr3e4_norm_fixed_5ep_seed44，保持同一LR变体与原V1结构/初值/1864963参数，仅迁移SLAKE与官方评分。完整双语Train，从零五轮44/42，batch2accum16/归一化False/3%warmup linear/clip1；P20 .3/S8 3e-5/Av10、maps、问题编码、Value LN和层门控1e-4；三套value_blocks及prefix_output含bias3e-4。保存3/4/5，固定epoch5完整双语Test，不根据Test调参或择优。精确参照slake/outputs/visual_selection_prefix/slake_v1_norm_fixed_5ep_seed44_20260928/eval_test/epoch_5（75.55），既有CPU身份/评分核验与图像簇10000/seed42配对函数复用。独立输出slake/outputs/visual_selection_prefix/<experiment>_<timestamp>_<pid>，日志/退出状态/配对JSON及ledger_fragment落盘；无新成绩，GPU仅用户执行，无自动关机/重试/其他seed/Validation。

## 2026-10-14 SLAKE V1读写投影LR3e-4完成：固定epoch5双语Test

实验slake_v1_read_write_lr3e4_norm_fixed_5ep_seed44，SLAKE model seed44/data seed42，从零五轮，保存3/4/5、固定epoch5全语言Test。唯一训练配置改动：value_blocks三套2560→64与prefix_output 192→2560含bias基础LR1e-4→3e-4；保留原V1 5/11/17地图、共同Value、Value LN和问题层门控1e-4、问题编码/maps1e-4、P20 .3/S8 3e-5/Av10 1e-4，原初值/1864963参数/batch2accum16/归一化False/clip1/3%warmup linear五轮及监督评分沿用。用户回传完整summary和paired JSON；2094题、1629正确、465错误，缺失/额外预测均0。精确Overall1629/2094=77.79369627507164，官方显示77.79；CLOSED84.33/OPEN73.45/KVQA63.67/VQA79.86/EN78.89/ZH76.67。

绑定原V1 slake/outputs/visual_selection_prefix/slake_v1_norm_fixed_5ep_seed44_20260928/eval_test/epoch_5（1582/2094）。表中分数由配对正确数计算，CI为variant−baseline百分点评价，10000次、seed42、官方img_name图像簇；子组探索性、未做多重比较校正。

| 分项 | 题数/图像簇 | 原V1 | 本次 | 差值pp | 本次独占/原版独占 | 配对95%CI |
|---|---|---:|---:|---:|---:|---|
| Overall |2094/180|75.549188|77.793696|+2.244508|134/87|[0.740397964,3.790786948]|
| OPEN |1258/180|70.826709|73.449921|+2.623211|88/55|[0.621057966,4.702975068]|
| CLOSED |836/180|82.655502|84.330144|+1.674641|46/32|[-0.242424242,3.593030026]|
| KVQA |267/103|55.430712|63.670412|+8.239700|30/8|[3.745222808,13.120738520]|
| VQA |1827/180|78.489327|79.857690|+1.368363|104/79|[-0.213131689,2.952438354]|
| EN |1061/96|77.285580|78.887842|+1.602262|57/40|[-0.397219464,3.692905734]|
| ZH |1033/96|73.765731|76.669894|+2.904163|77/47|[0.739269599,5.268297625]|

Overall净增47题；OPEN净增33/47（70.21%），KVQA净增22/47（46.81%），中文净增30/47（63.83%）。三个分类轴交叠，比例分别解释、不能累加。KVQA题型占12.75%而贡献46.81%净增，提示条件读写优化可能帮助知识型回答；当前证据没有直接测量知识获取、视觉定位或地图质量机制。同seed固定五轮对照支持该LR方案在本次SLAKE运行的净收益；单seed及在Test上的探索性比较限制保留，尚缺稳定性证据。PathVQA同方案用户报约58.88、相对原Validation59.3386约-0.46pp且CI待补，支持数据集依赖的线索，不能视为跨领域普遍改善。

产物根 /root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/visual_selection_prefix/slake_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261014_131109_40238；checkpoint checkpoints/epoch_5，预测/summary eval_test/epoch_5/slake_predictions.json与slake_summary.json，paired_vs_v1.json。来源为用户附件 C:/Users/11473/.codex/attachments/6ef0667e-a338-4363-a0cb-d0283e4f0cdc/已粘贴的文本.txt。代码准备提交5e7b85e；实际运行commit/库版本、参数审计/梯度及初始化预检实测、训练耗时/峰值显存本次未回传，标记待补，不能以准备提交代替实测。计时TTFT count2094 mean0.066743/p50 0.043332/p95 0.111187/min0.036273/max0.327175秒；TPOT0.020157秒/token、49.61token/s；request mean0.118714/p50 .089083/p95 .206633/min .060790/max .511097秒；生成5913token/后续3819，3次warmup排除，CUDA events logits-ready-v2，全2094条有效。计时与旧记录为跨运行观察，未构成严格速度对照。

保持原V1主版本及既有结果，本次作为已完成LR探索；停止于结果分析，不自动补seed/重训/调参。两账本和计划更新留本地，随后续相关代码提交。

## 2026-10-14 PathVQA正式V1 Test论文案例导出完成（一次性GPU授权已结束）

独立任务pathvqa_v1_test_paper_cases_seed44_20261014，使用原五轮V1 model44/data42固定epoch5；训练和checkpoint保持不变，完整Test成绩复用59.8006（6719题）。先CPU核对V1/CoCoOp/r8全部6719题的ID、RGB图像指纹、问题/参考/题型；筛8图95题候选并查看原图，随后在任何地图前固定心脏513/524/435、睾丸2212/2313/2269、烧伤5911/5918/5915，共3图9题。V1来自outputs/five_task_test_suite/suite_20261001_134036_879815/pathvqa_v1_5ep_seed44_epoch5_test，checkpoint为pathvqa/outputs/visual_selection_prefix/pathvqa_v1_norm_fixed_5ep_seed44_20260926_2/checkpoints/epoch_5；CoCoOp/r8分别绑定20260909/20260830的epoch3 Test，三轮/五轮差异明确；r2 Test当前实例未定位，未替代为r8同名。

正式三层代码5/11/17共同merger网格概率与问题层权重导出：单次eval/inference_mode prefill×9，额外独立重载同题513前向×1，三层地图/权重最大绝对差均0，tolerance1e-6通过。GPU前向总10次，无反向/优化器/训练/答案重生成；问题独立分词来源，答案复用已有Test预测。实际模型审计1864963参数；原始地图27张，每图有限且概率和约1，按H/2,W/2真实merger位置对应、排除临时视觉Prompt；三层原始概率/网格/权重保存JSON。显示全局共同log2(p/均匀概率)色阶[-23.032606,6.298742]，以0白色为中心的双侧线性色阶、opacity .45、bilinear；16位grid PNG另用统一全局概率max，避免逐图各自拉伸。

心脏513/524的map5/11/17 JS约1.6636e-5/1.2423e-6/4.6982e-6；513→435约.025157/.000460/.007861，权重由[.830,.007,.163]变[.326,.018,.656]，435仍全部答错。睾丸组最大JS小于.000331、权重L1小于.049，保留弱变化；2313的on the right/on right/right属措辞exact-match差异，病因问题含医学知识，不能仅凭原图验证。烧伤5911→5918 JS约.044637/.001211/.023785，浅/深权重.350/.635→.968/.030；泛问QDPT答hand、参考thermal burn，r8 thermal burns为措辞评分问题。候选为定向定性选择，原图医学判读需专家核实，地图变化与最终正确性分开解释；无新的总体准确率估计/定位因果/稳定性结论。

本机完整产物pathvqa/outputs/paper_cases_20261014/，远程outputs/paper_cases_20261014/：case_1/2/3.png及pdf、index.html、README.md、英文captions.md、raw_maps.json、selected_cases/candidates/policy、answers.csv、同图JS/TV/权重L1统计、确定性与provenance、原图与3份完整历史比较/summary及日志。地图执行commit5a72658，控制4a1a62d，Torch版本见map_provenance；编辑始终本机提交推送、服务器network_turbo后fast-forward pull。CPU首次压缩bytes hash与官方RGB指纹不同而中止，修正后8图通过；GPU首批数据完整落盘，shell收尾变量转义使外层返回1（记录在README），独立控制正确退出。用户明确更新的一次性GPU授权任务结束，AGENTS临时例外已移除，恢复后续GPU用户执行。完成两账本与计划更新，随相关绘图代码提交；停止，不启动其他GPU任务。


## 2026-10-15 补录：RSVQA-LR纯P20五轮seed44正式Test已完成

实验名 `rsvqa_lr_static_p20_norm_fixed_5ep_b4a8_seed44_20261012_232449_1085`，RESULT_ROOT `RSVQA/outputs/prompt_tuning/rsvqa_lr_static_p20_norm_fixed_5ep_b4a8_seed44_20261012_232449_1085`。用户回传stage=completed、exit_code=0；自动关机调用时间2026-10-13T02:30:04+08:00，shutdown_exit_code=0。本次补录纠正此前“已准备／缺少完成结果”的状态，保留历史记录。

RSVQA-LR，model seed44，沿既有入口data seed42、从零五轮、固定epoch5官方Test、batch4/accum8。受控配置为纯LLM静态P20，配置预算51,200参数，visual_prompt_length=0，冻结骨干，无动态条件分支；本次用户摘要未附实际参数审计和train_report。Overall84.5162%、AA85.4137%；rural_urban91.0、presence91.912、count66.8137、comp91.929；CI=None。实际执行commit、训练成本和完整summary元数据本次未提供。

论文主表与RSVQA分项表以此替换原暂代Visual18＋P20结果。历史Visual18＋P20（69,632参数，OA84.4362、AA85.7665）仍保留为独立配置。原V1 OA85.0360，较纯P20提高0.5198个百分点。来源为用户2026-10-15本轮回传；助手本次执行CPU记录和论文编译。

## 2026-10-15 PathVQA LoRA-r2后续范围更新

用户取消seed45／46训练及多seed扩展，理由为成本；seed44固定epoch5 Test既有57.42%与Validation结果继续保留。现有Validation配对报告不充作Test配对；seed44 Test配对统计目前仍缺回传，作为可选CPU统计保留。无新训练或评分结果。

## 2026-10-15 PathVQA LoRA-r2 seed44正式Test配对统计完成（纯CPU）

统计任务pathvqa_test_v1_vs_lora_r2_seed44_paired_20261015，复用两次已有seed44/data42从零五轮固定epoch5模型的Test预测，无新训练/推理/前向/GPU操作。r2 Test精确路径pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1/test_epoch5_20261010_095918_1103；V1为outputs/five_task_test_suite/suite_20261001_134036_879815/pathvqa_v1_5ep_seed44_epoch5_test。此前查找eval_test/epoch_5未定位r2的记录由本条补充路径；57.42%主表与原训练/Validation成绩保留。

CPU读取两份train_report，核验seed44/data42/epochs5、固定epoch5、归一化False；r2 rank2/alpha4/dropout.05/rsLoRAFalse/1769472参数、batch1accum32；V1 1864963参数/batch2accum16，两者有效batch32，微批次与累积方式差异保留。r2训练commit26d7a9ca1aa98340eba8c777b86916ab33fa4dc9及报告库版本2.8.0+cu128/5.0.0/1.12.0/PEFT.19.1为历史证据。完整6719唯一题目ID、858图像簇，逐题图像/问题/参考/答案类型/题型一致；按纯CPU官方metric重核prediction.normalize及correct flags、summary与题型，全部通过。两summary均Test/完整/32token/temperature0/raw/short-answer。

统计方向V1−r2，图像簇paired percentile bootstrap10000次seed42，每子组按自身图像簇计算；子组探索性、多重比较限制保留：

| 分项 | n/图像簇 | r2% | V1% | delta pp | V1独占/r2独占 | 配对95%CI |
|---|---|---:|---:|---:|---:|---|
| Overall |6719/858|57.41925882|59.80056556|+2.38130674|482/322|[1.498994658,3.274049903]|
| Yes/No |3362/839|89.50029744|91.37418203|+1.87388459|200/137|[0.834071836,2.916672805]|
| Free-form |3357/849|25.29043789|28.17992255|+2.88948466|282/185|[1.486318007,4.306245316]|
| what |2741/839|19.26304269|23.02079533|+3.75775265|240/137|[2.195387604,5.310071459]|
| where |431/429|68.21345708|67.98143852|−0.23201856|36/37|[−4.166666667,3.712296984]|
| how |139/116|12.94964029|11.51079137|−1.43884892|4/6|[−5.925925926,2.877697842]|
| other |18/15|44.44444444|27.77777778|−16.66666667|1/4|[−41.176470588,5.555555556]|
| when |6/5|0|16.66666667|+16.66666667|1/0|[0,37.5]|
| why |22/22|4.54545455|0|−4.54545455|0/1|[−13.636363636,0]|

V1正确4018/r2正确3858，净增160，双方共同正确3536/共同错误2379；YN净增63、开放净增97，其中what净增103，其余开放题型合计净减6。Overall与YN/FF/what区间低端为正；where差1题，区间跨零。结论限这两次固定seed44训练的现有Test预测，保留近似参数预算与microbatch差异；不推断跨seed稳定性或定位机制。

Windows独立产物pathvqa/outputs/test_paired_v1_r2_20261015/：report.md、paired_v1_minus_lora_r2.json、paired_results.csv、可复现标准库analysis.py、两套原产物与train_report及源SHA256。回传状态更正：计划同步服务器outputs/test_paired_v1_r2_20261015/的上传被自动权限审查拒绝，原因是逐题预测/参考及训练报告的外传授权范围需明确；实际交付仅本机，服务器保留原产物。服务器源码保持不变，无Git pull；CPU统计在本机完成。两账本和计划更新留本地，随后续相关代码提交；不做仅账本提交/推送。

## 2026-10-15 V1三层分支使用审计完成：用户GPU导出＋助手CPU分析

任务pathvqa_validation_first1000_three_branch_audit_20261015，三模型原始checkpoint全部固定epoch5、model44/data42、五轮训练；完整Validation成绩保持V1 59.3386/YN90.8800/FF27.8877、读写LR版58.8752/YN90.6240/FF27.2176、V20 57.8846/YN90.8160/FF25.0479。读取层分别代码5/11/17、5/11/17、7/15/23。精确训练目录：pathvqa/outputs/visual_selection_prefix/pathvqa_v1_norm_fixed_5ep_seed44_20260926_2；pathvqa/outputs/visual_selection_prefix/pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261014_092451_34346；pathvqa/outputs/v20/pathvqa_v20_deeper_three_l7_15_23_norm_fixed_5ep_seed44_20261013_170205_10331。LR版基于报告及日志优化器组唯一定位，value_projection/prefix_output3e-4，其他原组保持。各自已有eval_validation/epoch_5预测复用。

固定官方Validation原始0～999共1000题、122图，what428/yes-no475/where79/how14/other1/when2/why1，答案YN475/FF525；388种规范化问句。三模型共用清单hash 5cc1c48c508266aed345ad98cdeb8f88a39ba74a261a16f85e9c6e8806e9d861；图像RGB指纹、问句、参考与三套预测身份核验通过。用户执行GPU单次prefill每模型1000次，exports_completed_cpu_analysis_pending/exit0，完成commit c7265934d269c240bed41bab2b6d2e5f3ea4d147，Torch2.8.0+cu128/NumPy2.3.2、head FP32；无新生成回答/训练/更新。助手后续仅CPU分析，代码d0736d4。三checkpoint权重文件前后hash一致。

精确分解b_l=W_l ReLU(beta_l projected_LN_summary_l)，bias独立；最大绝对重建误差V1/LR/V20分别2.38419e-6/2.38419e-6/1.90735e-6，最大相对L2分别1.93354e-7/1.42585e-7/1.77662e-7，通过atol1e-5/rtol1e-4。同次native merger Value均值经原LN/投影/门控/输出分块形成uniform表征控制。保存真实概率网格、归一化/投影/加权64维摘要与最终分层偏移；临时视觉Prompt排除。

| 模型/层 | gate均值 | gate中位 | <.01 | <.05 | 最大gate比例 | 输出分量范数占比均值 | 占比中位 | merger地图熵中位 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1/5 |.328637|.001362|51.4%|52.2%|27.5%|29.825%|.136%|.906528|
| V1/11 |.530357|.994544|26.9%|47.1%|52.9%|52.889%|99.162%|.847177|
| V1/17 |.141006|.004094|51.2%|66.2%|19.6%|17.286%|.700%|.853987|
| LR/5 |.289255|.020180|47.6%|52.0%|45.3%|28.346%|2.546%|.780859|
| LR/11 |.576190|.935900|0%|10.5%|52.9%|55.617%|90.566%|.848494|
| LR/17 |.134555|.043921|40.6%|59.6%|1.8%|16.036%|4.975%|.730722|
| V20/7 |.177397|.008369|51.0%|52.9%|17.9%|18.817%|.946%|.354058|
| V20/15 |.765908|.983073|0%|0%|82.1%|73.862%|97.898%|.775104|
| V20/23 |.056694|.008552|51.3%|61.8%|0%|7.321%|1.162%|.675657|

第11层低参与具有问句条件性：V1 where79题中78题gate<.01，where中层平均gate.01587/平均分量占比1.647%，第5层平均gate.91050/平均占比88.003%；what的中层平均gate.64620/平均占比64.507%。122图中97图存在中层gate<.01，4图的所抽问题全部<.01；120图有<.05，34图所抽问题全部<.05。正确600题/错误400题中层平均gate.52877/.53273，依题型组成解释。第11层gate<.01的269题输出占比中位.2420%、P90 .6902%、最大1.1462%，地图熵中位.9910；gate .01～.05的202题占比中位1.6536%、P90 3.1824%。gate>=.5的529题占比中位99.7310%、熵中位.76097。三层完整门控分层数据见comparison.json/gate_strata。

LR版中层<.01覆盖0题、<.05覆盖105题；V1与LR“中层gate>=.5”的题目集合完全一致（529题），其余471题混合比例明显改变。where中层平均gate .01587→.32162、占比1.647%→25.454%，同时完整Validation where72.3716→64.3032，仅描述关联。输出头三块Frobenius范数1.7218/1.8012/1.5904→3.5480/3.4853/2.9288。V20中层15最小gate.07255，全部1000题> .05，成为更常见的主分支。优化目标仍以匹配协议的答题成绩为主。

同图不同规范化问句4174对/121图，按pair计权；三层JS中位V1 .136715/.135451/.315589，LR .016032/.067883/.019254，V20 .026860/.010778/.032298；beta L1变化中位1.55850/1.18774/.22278。408个同为what的问题对三层JS中位V1 .398882/.334668/.656452，LR .040715/.218913/.040666，V20 .029371/.011962/.059567。常见模板“what is present?”273次，中层beta .998282；“what does this image show?”87次，中层beta .000863；同属what呈现不同路由，问句形式与语义作用需要后续独立证据区分。真实/均匀整体偏移相对差中位.206495/.213155/.273276（对称平均范数作分母），属于表征反事实，未重新生成答案。

去bias抵消指数中位.008210/.030895/.020966、均值.049103/.073218/.102479；浅深分量余弦中位V1 .3382/LR .5863/V20 .7515。bias范数.041449/.110720/.041278、平均bias范数占比.0792%/.1698%/.0805%。零向量/近零分母均显式标缺；当前分量余弦均有1000条有效值。各层均值/中位/P10/P90、地图TV/最大概率倍率、块及输出分量范数、同图问句和题型/正确错误/联合分组完整保存。

结论：该固定子集显示问题相关的层间分工，原V1第11层为主要分支之一，低参与集中在where等问句；此前9例观察的覆盖范围由本条扩充。低门控样本的实际输出分量也较小；全局中层使用与局部低使用应分别解释。LR与V20改变分支使用及问题敏感性，当前诊断仅描述表征，保留因果/定位/模板频次/原顺序子集/单seed边界。所抽1000题正确数600/595/573，仅描述抽样子集；正式Validation原分数保持。

服务器独立目录outputs/v1_three_branch_audit_20261015/，Windows pathvqa/outputs/v1_three_branch_audit_20261015/。报告/逐题统计/分位数CSV/4张可比图/manifest/binding/完成记录已同步本机；解读interpretation.md与预览index.html本机生成。原始NPZ全量tar约552MiB正在低速后台下载，finish_raw_sync.py在下载完成后校验原tar SHA c063fdc71bd9cf05a1957c7cdcba459fa8169a270e09f4ab1f695f5535466d19、579031040字节，并只解压3000逐题NPZ与3份head参数，保留新版报告；状态raw_sync_status.json，最终镜像完成状态待确认。服务器原始3000份NPZ齐全且保留。CPU主审计完成，原始张量镜像仍进行中；不启动任何GPU或新实验。两账本及计划改动留本地，待下一次相关代码提交。

## 2026-10-15 原始张量本机同步已由用户取消

用户要求停止原始张量下载并删除本地原始包。本次已停止对应SCP与自动校验解压辅助进程，移除本机未完成tar（85229568字节）、head_transfer_check.npz（1843502字节）及同步辅助脚本。报告、图表、逐题JSON/CSV和分析结果保留；服务器原始NPZ保留，可作为恢复来源。此前“原始张量镜像同步中”状态由本条更正为“用户取消，本机原始文件已清理”，后续不自动下载该原始包。账本改动留本地。

## 2026-10-16 V1读写头LR3e-4三任务完成（用户回传）

控制变量：沿用原V1，仅value_blocks与prefix_output基础LR由1e-4升至3e-4；其余结构、初始化及各数据集原五轮协议保持，1864963参数、data seed42。RSVQA batch4/累积8、PathVQA/SLAKE batch2/累积16；固定epoch5，分别为Test/Validation/完整双语Test。三任务用户回报stage=completed、exit_code=0；本条来源为用户终端摘要，训练commit、成本、完整预测身份及配对CI待产物核验。

| 数据集 | Seed | Overall | 其他指标 |
| --- | ---: | ---: | --- |
| RSVQA-LR Test | 44 | 85.7657 | AA86.6287；rural_urban92.0/presence91.4721/count70.1391/comp92.9035 |
| PathVQA Validation | 45 | 59.2427 | Yes/No90.9440/Free-form27.6324；how10.0775/other7.1429/what22.2920/when0/where69.1932/why4.7619；开放题题型macro18.9112 |
| SLAKE Test | 45 | 76.93 | CLOSED82.66/OPEN73.13；KVQA56.93/VQA79.86；EN78.61/ZH75.22 |

精确输出根（均相对于服务器项目根）：
- RSVQA/outputs/visual_selection_prefix/rsvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261015_215243_3163
- pathvqa/outputs/visual_selection_prefix/pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed45_20261016_024534_10401
- slake/outputs/visual_selection_prefix/slake_v1_read_write_lr3e4_norm_fixed_5ep_seed45_20261016_080432_18256

相对原V1同seed：RSVQA44 +0.7297pp（85.0360→85.7657），距CoCoOp-style86.1455仍差0.3798pp；PathVQA45 +0.7350pp（58.5077→59.2427）；SLAKE45 +0.62pp（76.31→76.93）。结合已有seed44，PathVQA两seed均值新59.05895/原58.92315，差+0.13580pp；SLAKE两seed均值新77.36185/原75.92959，差约+1.43225pp。PathVQA44下降、45上升；SLAKE两seed同向上升。当前以匹配split的点估计描述，多seed稳定性及配置切换待seed46和产物核验；历史原版结果保持。

## 2026-10-17 V1读写头LR3e-4 PathVQA seed46完成

实验pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed46，PathVQA model46/data42，从零五轮固定epoch5完整Validation（6259题、832图像簇）。控制变更沿用本系列：仅value_blocks与prefix_output基础LR1e-4→3e-4；原V1结构、初始化、1864963参数、其他组LR、batch2/累积16、修正归一化、3%warmup与五轮线性衰减保持。来源为用户本轮终端回传，精确summary及运行commit/成本待核验。

Overall59.64（本轮显示两位小数），Yes/No90.6240，Free-form28.75（显示两位）；题型how10.8527/other7.1429/what23.8619/when7.6923/where67.4817/why4.7619/yes-no90.624。独立图像簇95%CI[58.18,61.09]；配对差值CI待补。TTFT count6259 mean.085523/p50 .085247/p95 .091219/min .060196/max .460127秒，TPOT .035026秒/token、28.55token/s；request mean .172869/p50 .145791/p95 .281339/min .100649/max .777915秒。计时为跨运行观察。

服务器输出/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed46_20261017_104312_1230；预测/summary为eval_validation/epoch_5/pathvqa_predictions.json及pathvqa_summary.json。

按现有显示精度，读写LR三seed44/45/46 Overall58.8752/59.2427/59.64，均值±样本标准差约59.2526±.3825；原V1为59.3386/58.5077/58.7314，58.8592±.4299。均值提高约.3934pp，各seed点差约-.4634/+.7350/+.9086pp。新LR三seed Free-form27.2176/27.6324/28.75，约27.8667±.7926；原约27.2602±.6074，均值提高约.6065pp。统计保留显示精度边界，待精确JSON统一刷新。三seed支持将新LR列为优先主配置候选；正式Test与原版Test分开保留，最终比较待固定新配置Test。账本本地留待相关代码提交。

## 2026-10-17 V1读写头LR3e-4 PathVQA三seed正式Test完成（用户回传）

实验系列pathvqa_v1_read_write_lr3e4_norm_fixed_5ep，PathVQA seeds44/45/46，固定各自五轮epoch5 checkpoint Test。控制改动仍为value_blocks与prefix_output基础LR1e-4→3e-4，其余沿用原V1；1864963参数。来源为用户TEST_DONE与汇总JSON；本轮未提供精确Test输出路径、逐题预测/配对CI、运行commit及成本，均待补。对应训练目录此前已记录，Test独立目录保持待核验。

| 指标 | seed44 | seed45 | seed46 | 均值 | 样本标准差ddof1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall |58.9225|59.3094|58.8629|59.0316|.24242044|
| Yes/No |90.7496|90.6008|91.0470|90.79913333|.22718665|
| Free-form |27.0480|27.9714|26.6309|27.21676667|.68600051|
| how |10.0719|11.5108|10.0719|10.55153333|.83074930|
| other |38.8889|38.8889|16.6667|31.4815|12.82999315|
| what |22.2911|22.5100|22.4371|22.41273333|.11146570|
| when |0|0|0|0|0|
| where |63.8051|69.1415|60.5568|64.50113333|4.33446829|
| why |4.5455|4.5455|4.5455|4.5455|0|

对照原V1 Test Overall59.1209±.7169、YN90.8685±.4402、FF27.3260±1.0709，新LR均值差约-.0893/-.0694/-.1092pp；Overall样本SD约下降66.2%，范围1.4288→.4465pp。逐seed Overall点差-.8781/+.1190/+.4911pp。描述为均值接近、当前三seed观察波动缩小；统计显著性及总体稳定性仍需相应证据。where新LR三seed仍有4.3345pp标准差，整体稳定与题型稳定分开呈现。

Validation新LR均值59.2526、原58.8592与本条正式Test各自保留。此前助手“足以支持切换”的判断补充为：新LR提供跨数据集改善及PathVQA Test相近均值、更小观察波动的权衡；Test分数按固定方案完整报告。历史原配置、消融和案例身份保持。SLAKE/RSVQA收益为已有独立记录，不据此宣称每个数据集或每个seed均提升。账本改动留本地，随下一次相关代码提交。


## 2026-10-17 论文配置身份同步

用户确认论文采用读写头LR3e-4为最终配置，原LR1e-4保留为基础配置。主表与分项表同时列两者；PathVQA最终Test三seed59.0316±.2424，SLAKE44为77.793696，RSVQA44为85.7657。结构消融、已有心脏/烧伤热图、对LoRA-r2的Test配对[1.498995,3.274050]及SLAKE错误审阅均明确对应基础配置。新增前1000题三层使用统计附录。此项为论文呈现更新，未新增训练或评分结果。最终配置对r2的Test配对待已有预测核验：本次SSH历史端口11254及本机配置端口31189均连接拒绝，未读取到新文件，保留现有分数来源边界。
## 2026-10-20 SLAKE最终读写LR3e-4 V1 seed44 vs LoRA-r2：既有Test配对与60题审阅完成

纯CPU只读审计，官方完整双语Test2094题/180图；逐ID/图像引用/问题/参考核验，官方评分器重算与保存comparisons/summary一致，无模型加载、新生成、训练或GPU命令。V1精确绑定slake/outputs/visual_selection_prefix/slake_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261014_131109_40238/checkpoints/epoch_5，r2绑定slake/outputs/lora/slake_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261010_101607_1852/checkpoints/epoch_5；双方model44/data42、五轮固定epoch5、修正累积归一化。V1读写实际优化器组3e-4；r2 rank2/alpha4/dropout.05。V1 microbatch2/累积16、1864963参数；r2 microbatch1/累积32、1769472参数，近似等参数预算且有效batch32，保留适配/优化差异。执行本机标准库源码，训练提交/版本、完整生成参数及源文件/数据SHA256保存在binding.json。

差值方向V1−r2，图像簇配对bootstrap10000次seed42：

|分组|题/图|最终V1|r2|差值pp|V1/r2独占|配对95%CI|
|---|---|---:|---:|---:|---|---|
|Overall|2094/180|77.793696|80.802292|−3.008596|69/132|[−4.405941,−1.657108]|
|OPEN|1258/180|73.449921|77.106518|−3.656598|45/91|[−5.603165,−1.772657]|
|CLOSED|836/180|84.330144|86.363636|−2.033493|24/41|[−3.864749,−.242410]|
|KVQA|267/103|63.670412|68.539326|−4.868914|10/23|[−9.722222,−.358423]|
|VQA|1827/180|79.857690|82.594417|−2.736727|59/109|[−4.157481,−1.340757]|
|EN|1061/96|78.887842|81.432611|−2.544769|35/62|[−4.502024,−.586496]|
|ZH|1033/96|76.669894|80.154889|−3.484995|34/70|[−5.320197,−1.698302]|

共同正确1560、共同错误333，r2净多63题；OPEN贡献46/63，VQA50/63。相对基础LR V1 75.5492，最终V1净提高47题，距r2点差5.2531→3.0086pp。子组探索性无多重校正；固定模型图像区间不推断训练seed总体。

沿原20261013规则重新抽样seed42，r2独占40/V1独占20，题型×答案类型×语言分层、排序ID后shuffle，60题涉及52图，保存完整清单，无手动替换。助手查看六张原图接触表并逐题写证据，非医学专家临床裁定；多标签V视觉/属性/位置50、K功能/知识12、E表达/粒度16、A题目标注疑义15，52题保留不确定。r2独占40题标签34/8/11/10、不确定35；V1独占20题16/4/5/5、不确定17。配额样本与多标签仅描述抽样内容，不外推总体原因比例、不把KVQA等同知识原因。

六代表qid12800/13356/12822/13816/13471/12507：功能列表遗漏；有/是的；肾参照bone marrow/bottom spine；脑MRI配右上叶式参考；不可以/不是；下左肺/心脏异常归属。表达与内容差异双向存在，疑似标注及临床判断保留不确定，官方评分保持。本次分析不能将r2优势全部归为医学知识或视觉定位。

Windows独立产物slake/outputs/cpu_final_lr_vs_r2_20261020/：report.md、paired_v1_minus_r2.json、binding.json、all_paired_rows、sample_60、manual_annotations/reviewed_60、review_table、six_cases、52原图/6接触表及两套原始评分/训练报告和数据清单。服务器28421端口只读取原文件；未修改源码或服务器产物。本机首次分析误用r2 model_seed字段，在计算前KeyError停止；核对实际seed字段后修复并全量通过，未形成错误结果。基础LR既有审阅独立保留，不覆盖。CPU脚本与账本随本次相关代码提交；到报告停止。



## 2026-10-20 补录：读写LR3e-4四项消融及论文分数据集配置

四项训练与Validation结果由用户完成，本次CPU读取已有summary和train_report补录；完整参照58.8752，6259题/832图像簇，固定epoch5、修正梯度累积归一化。配对区间为用户回传的10000次图像簇bootstrap、seed42，四项Overall区间均跨零。问句分组报告见同目录ablation_overlap_report.md，为事后探索。

```json
{
  "experiment": "pathvqa_v1_read_write_lr3e4_c_qmap_norm_fixed_5ep_seed44",
  "dataset": "PathVQA",
  "seed": 44,
  "data_seed": 42,
  "epochs": 5,
  "split": "Validation",
  "controlled_change": "c_qmap",
  "read_write_lr": 0.0003,
  "overall": 58.4119,
  "yes_no": 88.416,
  "free_form": 28.4939,
  "per_question_type": {
    "how": 8.5271,
    "other": 14.2857,
    "what": 22.9592,
    "when": 0.0,
    "where": 71.8826,
    "why": 4.7619,
    "yes/no": 88.416
  },
  "parameters": 1815811,
  "paired_ci_ablation_minus_full": [
    -1.2727,
    0.3387
  ],
  "output": "pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_read_write_lr3e4_c_qmap_norm_fixed_5ep_seed44_20261019_171742_1166/checkpoints/epoch_5",
  "local_audit": "E:\\work\\py\\Qwen3-VL-modify-test\\pathvqa\\outputs\\where_seed_audit_20261020\\c_qmap"
}
```

```json
{
  "experiment": "pathvqa_v1_read_write_lr3e4_c_image_only_norm_fixed_5ep_seed44",
  "dataset": "PathVQA",
  "seed": 44,
  "data_seed": 42,
  "epochs": 5,
  "split": "Validation",
  "controlled_change": "c_image_only",
  "read_write_lr": 0.0003,
  "overall": 58.4438,
  "yes_no": 90.016,
  "free_form": 26.9623,
  "per_question_type": {
    "how": 8.5271,
    "other": 14.2857,
    "what": 21.6641,
    "when": 0.0,
    "where": 68.2152,
    "why": 4.7619,
    "yes/no": 90.016
  },
  "parameters": 1470339,
  "paired_ci_ablation_minus_full": [
    -1.2263,
    0.3635
  ],
  "output": "pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_read_write_lr3e4_c_image_only_norm_fixed_5ep_seed44_20261019_203001_1166/checkpoints/epoch_5",
  "local_audit": "E:\\work\\py\\Qwen3-VL-modify-test\\pathvqa\\outputs\\where_seed_audit_20261020\\c_image_only"
}
```

```json
{
  "experiment": "pathvqa_v1_read_write_lr3e4_c_no_visual_norm_fixed_5ep_seed44",
  "dataset": "PathVQA",
  "seed": 44,
  "data_seed": 42,
  "epochs": 5,
  "split": "Validation",
  "controlled_change": "c_no_visual",
  "read_write_lr": 0.0003,
  "overall": 58.9871,
  "yes_no": 90.272,
  "free_form": 27.792,
  "per_question_type": {
    "how": 7.7519,
    "other": 14.2857,
    "what": 22.4882,
    "when": 7.6923,
    "where": 69.4377,
    "why": 4.7619,
    "yes/no": 90.272
  },
  "parameters": 1846531,
  "paired_ci_ablation_minus_full": [
    -0.6678,
    0.8921
  ],
  "output": "pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_read_write_lr3e4_c_no_visual_norm_fixed_5ep_seed44_20261019_234027_1166/checkpoints/epoch_5",
  "local_audit": "E:\\work\\py\\Qwen3-VL-modify-test\\pathvqa\\outputs\\where_seed_audit_20261020\\c_no_visual"
}
```

```json
{
  "experiment": "pathvqa_v1_read_write_lr3e4_evidence_token_norm_fixed_5ep_seed44",
  "dataset": "PathVQA",
  "seed": 44,
  "data_seed": 42,
  "epochs": 5,
  "split": "Validation",
  "controlled_change": "evidence_token",
  "read_write_lr": 0.0003,
  "overall": 58.6835,
  "yes_no": 90.752,
  "free_form": 26.7071,
  "per_question_type": {
    "how": 7.7519,
    "other": 7.1429,
    "what": 21.2716,
    "when": 7.6923,
    "where": 69.1932,
    "why": 0.0,
    "yes/no": 90.752
  },
  "parameters": 1864963,
  "paired_ci_ablation_minus_full": [
    -1.0602,
    0.6757
  ],
  "output": "pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_read_write_lr3e4_evidence_token_norm_fixed_5ep_seed44_20261020_024446_1166/checkpoints/epoch_5",
  "local_audit": "E:\\work\\py\\Qwen3-VL-modify-test\\pathvqa\\outputs\\where_seed_audit_20261020\\evidence_token"
}
```

论文设置更新：用户确认PathVQA主结果、多seed、组件消融与案例统一采用读写头LR1e-4；SLAKE/RSVQA-LR主结果采用3e-4。两个LR的全部既有结果和高LR消融继续保存在论文附录，历史账本不替换。SLAKE错误分析更新为20261020高LR对r2的2094题/180簇配对及60题/52图审阅。此呈现选择为回顾性整理，不新增验证集择优声明。


## 2026-10-22 已完成：最终LR投稿证据收集、CPU配对及六题新案例地图

依据`sn-article-template/server_handoff_20261022.md`，在10483实例核对19套既有PathVQA训练/评分产物：完整新LR三seed各Validation/Test；Image-only/C-qmap/C-noVisual各三seedValidation；seed44 C-static/A/B与LoRA-r2 Test。既有原始checkpoint、预测与NPZ保持原位；无训练、参数更新、额外seed或全量重新评估。来源路径/训练提交/runtime/optimizer/文件SHA256见独立包`source_manifest.json`。本机实现CPU收集和参数化案例导出入口，4305d0d提交推送后按标准服务器快进同步。

Validation6259题/832图，Test6719题/858图；逐题核对ID、图像、原始问题/答案、官方题型、预测归一化与正确性。汇总采用整数正确数：完整Validation59.25334185±0.3836、Image-only57.37338233±1.2939、C-qmap59.11487458±0.6666、C-noVisual58.83261437±0.2815（样本SD/ddof1，具体末位以JSON为准）。完整Test三seed58.92245870/59.30942104/58.86292603，均值59.03160192±0.2424。总体/Yes-No/Free-form及全部官方题型、题数/簇数、逐seed差和均值/SD存JSON/CSV；旧对话显示值的末位舍入保留，完整减qmap均值本次四位显示0.1385pp。

所有新配对统一完整QDPT减对照，10000次、seed42、逐图像簇percentile95%CI，子组按相应图片抽样。使用NumPy PCG64；历史Python Random区间保持独立，有限次抽样差异不覆盖旧记录。三seedSD与固定模型的图片抽样区间分别报告。

|比较（seed44）|完整/对照Overall|差值pp|95%图像配对CI|完整/对照独占正确|
|---|---|---:|---|---|
|Test vs LoRA-r2|58.92245870/57.41925882|+1.50319988|[+0.61138367,+2.39468281]|449/348|
|Validation vs C-static|58.87521968/56.73430260|+2.14091708|[+1.26847215,+3.00741319]|402/268|
|Validation vs A|58.87521968/55.90349896|+2.97172072|[+2.07475287,+3.83660829]|482/296|
|Validation vs B|58.87521968/58.68349577|+0.19172392|[-0.68439448,+1.05735815]|349/337|

Test vs r2共同正确3510、共同错误2412。所有题型及另外9组同seed消融配对见`paired/`。C-static/A训练报告确认五轮、data42、batch2/累积16、corrected normalization、保存3/4/5；两者均删除此次调LR的value_blocks/prefix_output，保留参数组LR保持。C-static初始化报告equal=true；A既有shared-init报告fresh_V0_seed44/equal=true/34张量，并有首批alpha校准RMS比1.0及RNG恢复记录，故seed44可按当前完整参照复用，A仍为整套映射消融。

新LR分支审计复用`outputs/v1_three_branch_audit_20261015/lr3e4`既有结果，固定Validation前1000题/122图，SHA256=`5cc1c48c508266aed345ad98cdeb8f88a39ba74a261a16f85e9c6e8806e9d861`。三层分量范数占比均值约28.35%/55.62%/16.04%，总体/what/where门控与地图熵/范数统计另存表图；这些为表征描述量，未宣称因果贡献。

本次用户单独授权六题GPU案例prefill；AGENTS已登记任务例外并完成后失效。加载精确`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261014_092451_34346/checkpoints/epoch_5`，执行提交4305d0d6ae66ef41a0c46c7ae1ce459c57bb3856，PyTorch2.8.0+cu128。固定心脏513/524/435、烧伤5911/5918/5915，仅eval/inference_mode各一次prefill，无标签、无optimizer，生成调用0；回答来自新LR完整Test存档，CoCoOp/r8保留历史三轮回答及来源。六题共18张真实merger网格地图，层5/11/17及gate、原图RGB校验、两组PNG/PDF、六题答案表、英文图注与18份单图JSON已导出。心脏三题地图JS很小（约2.54e-6至1.34e-4 nats），烧伤题变化更大（约.00109至.03071），不把热图对比当定位有效性证明；保留错误回答和全部预先固定案例。

Windows与服务器报告包：`outputs/paper_final_evidence_20261022_01/`，含README/report、source_manifest、Validation/Test三seedCSV/JSON、paired全题型区间、branch_current_lr表图、cases。PNG/PDF采用统一log2(p/uniform)色阶[-10.661909,5.481860]，打印图opacity0.60，已按页宽检查。旧模型案例和所有历史分数保留。GPU导出进程已退出，单次授权结束；任务到报告交付停止。

制图执行补记：服务器原有Pillow版render成功；后续打印版finalizer因服务器缺reportlab在import阶段退出。无模型执行或产物评分影响，改用Windows现有CPU依赖完成打印PDF、页宽预览、分支图及最终报告，再同步回服务器；未安装或修改服务器Python环境。补强的CPU审计在`outputs/paper_final_evidence_20261022_cpu_refresh/`成功完成，R2实测trainable=1769472、A/C-static独立初始化审计和first1000清单文件SHA256已补入最终source_manifest。原始预测/权重及历史结果均保持原位。

## 2026-10-21 待运行：Image-only与C-qmap补seed45/46

用户授权准备四项串行入口：Image-only45→46→C-qmap45→46。复用已有消融实现及读写头3e-4 V1协议，PathVQA data42、五轮、batch2/累积16、归一化修正、保存3/4/5、固定epoch5完整Validation。预计参数分别1470339/1815811。实验名为`pathvqa_v1_read_write_lr3e4_c_image_only_norm_fixed_5ep_seed45`、seed46及`pathvqa_v1_read_write_lr3e4_c_qmap_norm_fixed_5ep_seed45`、seed46；独立时间戳目录位于`pathvqa/outputs/visual_selection_prefix/ablations/`。每项与已绑定同seed完整V1计算图像簇配对CI10000次seed42。入口`pathvqa/run_v1_read_write_qmap_image_only_seeds45_46.sh`，suite保存配置/commit/runs.tsv/阶段退出状态，失败即停、无重试或关机。本机Bash语法检查通过，GPU全部由用户启动；当前无新训练、评分或结果。

## 2026-10-21 用户回传：高LR C-noVisual三seed及论文统一设置

PathVQA，data seed42，model44/45/46，五轮固定epoch5 Validation，读写头3e-4；受控变化为移除Visual18，参数1846531，完整参照1864963。新增45/46实验语义名分别为pathvqa_v1_read_write_lr3e4_c_no_visual_norm_fixed_5ep_seed45及seed46；精确带时间戳输出路径、完整summary和训练报告本轮未提供。源为用户对话回传，未进行GPU操作。

|seed|完整Overall|noVisual Overall|noVisual减完整|
|---|---:|---:|---:|
|44|58.8752|58.9871|+0.1118|
|45|59.2427|59.0030|-0.2397|
|46|59.6421|58.5077|-1.1344|
|均值|59.2533|58.8326|-0.4208|

seed46配对图像簇95%CI[-1.9537,-0.3107]，Free-form差-2.2974、what差-2.1978，Yes/No基本持平；其余完整分项和成本未回传。保留旧seed46显示59.64，新用户精度59.6421用于本次三seed汇总。18,432视觉提示参数占完整预算约0.9883%；三运行均值支持保留视觉提示的成本收益判断，收益随seed变化。

论文呈现决定由本条更正20261020分数据集学习率决定：用户确认三个数据集统一采用读写LR3e-4，旧LR压缩为附录单表。已更新接受项2/3/4/7/8/10；主消融项5/6待讨论，案例、分项表与Test配对等项9进入计划待办。未宣称这些待办已完成；旧实验记录全部保留。


## 2026-10-22 用户回传完成：新LR Image-only与C-qmap seed45/46

PathVQA，model seed45/46、data seed42，五轮固定epoch5完整Validation，读写头3e-4；沿既有batch2/累积16及修正归一化协议。来源为用户本轮终端回传，本次仅CPU记账与汇总；训练commit、成本、完整train_report及summary本轮未提供。参照同seed完整QDPT；全Validation 6259题，832图像簇。配对方向消融减完整，paired数组顺序为[差值pp,消融独占正确,完整独占正确,95%CI下限,上限]；配对流程沿既有入口图像簇10000次、seed42。记录保留用户回传精度。

```json
{
  "mode": "c_image_only",
  "seed": 45,
  "overall": 55.9355,
  "yes_no": 88.448,
  "free_form": 23.5163,
  "types": {
    "how": 8.5271,
    "other": 7.1429,
    "what": 19.3093,
    "when": 7.6923,
    "where": 56.4792,
    "why": 4.7619,
    "yes/no": 88.448
  },
  "paired": {
    "overall": [
      -3.3072,
      290,
      497,
      -4.1978,
      -2.3887
    ],
    "yes_no": [
      -2.496,
      103,
      181,
      -3.5714,
      -1.4276
    ],
    "free_form": [
      -4.1161,
      187,
      316,
      -5.5823,
      -2.6649
    ],
    "what": [
      -2.9827,
      148,
      224,
      -4.494,
      -1.4159
    ],
    "where": [
      -12.7139,
      35,
      87,
      -17.8922,
      -7.5795
    ]
  },
  "experiment": "pathvqa_v1_read_write_lr3e4_c_image_only_norm_fixed_5ep_seed45",
  "output": "pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_read_write_lr3e4_c_image_only_norm_fixed_5ep_seed45_20261021_104337_1478",
  "controlled_change": "共享可学习地图Query及全局共享层权重，删除问题编码器"
}
```

```json
{
  "mode": "c_image_only",
  "seed": 46,
  "overall": 57.7409,
  "yes_no": 89.696,
  "free_form": 25.8775,
  "types": {
    "how": 10.8527,
    "other": 14.2857,
    "what": 21.5071,
    "when": 0,
    "where": 60.1467,
    "why": 4.7619,
    "yes/no": 89.696
  },
  "paired": {
    "overall": [
      -1.9013,
      269,
      388,
      -2.7268,
      -1.0628
    ],
    "yes_no": [
      -0.928,
      106,
      135,
      -1.8975,
      0
    ],
    "free_form": [
      -2.8717,
      163,
      253,
      -4.2031,
      -1.519
    ],
    "what": [
      -2.3548,
      124,
      184,
      -3.8554,
      -0.9346
    ],
    "where": [
      -7.335,
      34,
      64,
      -12.0098,
      -2.6829
    ]
  },
  "experiment": "pathvqa_v1_read_write_lr3e4_c_image_only_norm_fixed_5ep_seed46",
  "output": "pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_read_write_lr3e4_c_image_only_norm_fixed_5ep_seed46_20261021_135520_1478",
  "controlled_change": "共享可学习地图Query及全局共享层权重，删除问题编码器"
}
```

```json
{
  "mode": "c_qmap",
  "seed": 45,
  "overall": 59.1948,
  "yes_no": 89.44,
  "free_form": 29.0364,
  "types": {
    "how": 10.8527,
    "other": 14.2857,
    "what": 23.0769,
    "when": 0,
    "where": 74.8166,
    "why": 0,
    "yes/no": 89.44
  },
  "paired": {
    "overall": [
      -0.0479,
      289,
      292,
      -0.8351,
      0.7318
    ],
    "yes_no": [
      -1.504,
      77,
      124,
      -2.3663,
      -0.642
    ],
    "free_form": [
      1.404,
      212,
      168,
      0.2148,
      2.6478
    ],
    "what": [
      0.7849,
      160,
      140,
      -0.4853,
      2.1204
    ],
    "where": [
      5.6235,
      45,
      22,
      1.7115,
      9.5355
    ]
  },
  "experiment": "pathvqa_v1_read_write_lr3e4_c_qmap_norm_fixed_5ep_seed45",
  "output": "pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_read_write_lr3e4_c_qmap_norm_fixed_5ep_seed45_20261021_170747_1478",
  "controlled_change": "共享可学习地图Query，保留问题条件层权重"
}
```

```json
{
  "mode": "c_qmap",
  "seed": 46,
  "overall": 59.738,
  "yes_no": 90.72,
  "free_form": 28.8449,
  "types": {
    "how": 13.1783,
    "other": 7.1429,
    "what": 23.1947,
    "when": 0,
    "where": 71.8826,
    "why": 4.7619,
    "yes/no": 90.72
  },
  "paired": {
    "overall": [
      0.0959,
      268,
      262,
      -0.6337,
      0.8379
    ],
    "yes_no": [
      0.096,
      112,
      109,
      -0.8496,
      1.0265
    ],
    "free_form": [
      0.0957,
      156,
      153,
      -1.0073,
      1.2018
    ],
    "what": [
      -0.6672,
      115,
      132,
      -1.8468,
      0.5092
    ],
    "where": [
      4.401,
      37,
      19,
      0.9732,
      8.0493
    ]
  },
  "experiment": "pathvqa_v1_read_write_lr3e4_c_qmap_norm_fixed_5ep_seed46",
  "output": "pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_read_write_lr3e4_c_qmap_norm_fixed_5ep_seed46_20261021_202052_1478",
  "controlled_change": "共享可学习地图Query，保留问题条件层权重"
}
```

三seed（44/45/46）Overall汇总，按已回传显示精度计算样本SD（ddof=1）：

```json
{
  "完整QDPT": {
    "mean": 59.25333333333333,
    "sample_sd": 0.38356056019008683,
    "full_minus_variant": 0.0
  },
  "Image-only": {
    "mean": 57.373400000000004,
    "sample_sd": 1.2939027822831235,
    "full_minus_variant": 1.8799333333333266
  },
  "C-qmap": {
    "mean": 59.1149,
    "sample_sd": 0.6666508156448905,
    "full_minus_variant": 0.13843333333333163
  }
}
```

Image-only三个seed点估计均低于完整模型，seed45/46的Overall配对区间均在零下；完整条件配置平均高约1.88pp。C-qmap总体均值低约0.14pp，三个seed Overall差值区间均跨零；其where三个seed均高于完整模型，保留整体与题型的不同表现。参数容量差异保留，区间针对固定训练模型的图像抽样。未产生新的GPU结果或新逐题统计，不将用户回传标记为本机产物身份复核。

## 2026-12-15 实验七完成，PathVQA 取消推理短答指令

实验名 `qdpt7_no_instruction_seed44_epoch5_20261215`。用户在 AutoDL 执行一次完整 Validation，助手仅核查文件并在 Windows 用 CPU 配对。正式 V1，1,864,963 个可训练参数，模型 seed44、训练数据 seed42，读写投影 LR 3e-4，梯度累积归一化修正版，固定五轮的 epoch5。基线复用投稿存档，唯一评估改动为 `--no-instruction`，去掉语言模型问题末尾的换行和 “Answer with only a short answer.”。条件分支始终单独读取原始问题。两次均用 visual-selection-prefix、/root/autodl-tmp/model、/root/autodl-tmp/dataset/pathVQA、temperature 0、max_new_tokens 32、raw 全文、完整验证集。未重训，未评估 Test。

服务器项目根目录 `/root/autodl-tmp/Qwen3-VL-modify-test`。原训练目录 `pathvqa/outputs/visual_selection_prefix/pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261014_092451_34346`，权重 `checkpoints/epoch_5`，基线 `eval_validation/epoch_5`。本次服务器输出和本机结果目录均为项目下 `pathvqa/outputs/qdpt7_no_instruction_seed44_epoch5_20261215/`。本机含原始 summary、comparisons、details、predictions，reference/ 下为基线预测，配对和诊断见 paired_results.json、template_diagnostics.json、changed_answers.csv。基线 summary、comparisons、train_report、predictions 的 SHA256 与投稿包 source_manifest.json 一致。新 summary SHA256 为 37bb82ecfd58b21231d0331465061af6c1fc26cb4c5c002a08e094f76731492b。

6,259 题，832 图像簇。逐题核验 ID、图像、问题、参考、题型和规范化判分，新增预测全部成功。差值为去指令减原版，单位为百分点。复用 diagnostics/collect_paper_final_evidence.py 的 paired，按图像簇配对重采样 10,000 次，NumPy PCG64 seed42，百分位 95% 区间。固定 checkpoint 下的图片抽样区间，子组为探索性分析，未校正多重比较。

| 分组 | 题数 | 原始 % | 去指令 % | 差值 pp | 改对 / 改错 | 配对 95% CI |
|---|---:|---:|---:|---:|---:|---|
| Overall | 6259 | 58.8752 | 60.5688 | +1.6936 | 231 / 125 | [1.1266, 2.2530] |
| Yes/No | 3125 | 90.6240 | 91.6160 | +0.9920 | 70 / 39 | [0.3538, 1.6351] |
| Free-form | 3134 | 27.2176 | 29.6107 | +2.3931 | 161 / 86 | [1.4628, 3.3217] |
| what | 2548 | 22.6060 | 23.2732 | +0.6672 | 88 / 71 | [-0.1970, 1.5528] |
| where | 409 | 64.3032 | 77.0171 | +12.7139 | 65 / 13 | [8.8014, 16.8293] |
| how | 129 | 7.7519 | 13.1783 | +5.4264 | 8 / 1 | [0.8000, 10.4839] |
| other | 14 | 14.2857 | 7.1429 | -7.1429 | 0 / 1 | [-23.0769, 0.0000] |
| when | 13 | 7.6923 | 7.6923 | 0 | 0 / 0 | [0, 0] |
| why | 21 | 4.7619 | 4.7619 | 0 | 0 / 0 | [0, 0] |

Overall 正确 3685→3791，净增 106，共同正确 3560，共同错误 2343。原始和归一化预测各变化 1151 题，795 题两次均错且预测有变化。开放题题型宏平均 20.2335→22.1776。去指令独立 Overall 图像簇 95% CI [59.1018, 61.9899]，官方 2000 次 seed42。原始回答空白分词均长 1.3299→1.3938，超过 5 词 88→120 题，空答和多行均为 0。231 道改对题中 164 道词数相同、44 道变短、23 道变长。生成 token 总量 18687→18864，TTFT 均值 52.621→57.409 ms，请求均值 109.199→110.162 ms，跨运行计时仅供参考。

沿用既有 where 模板划分。where is this? 共 232 题，141→188 正确，净增 47，+20.2586pp [14.6552, 25.8621]，其中参考为 oral 的题净增 27。其余 177 道 where 净增 5，+2.8249pp [-2.8249, 8.4746]。剔除该模板后全体剩余 6027 题仍净增 59，+0.9789pp [0.4475, 1.5005]。固定 V1 seed44 对评估模板敏感，收益集中于部分高频问句。该结果不推断空间定位能力、其他种子、其他模型或 Test 表现。保留原稿成绩和原评估设置。

## 2026-12-15 实验七对照 LoRA-r8，qdpt7_lora_r8_no_instruction_seed44_20261215

PathVQA Validation，seed44 固定 epoch3，仅移除短答指令。Overall 59.3386% → 61.5434%（3714 → 3852/6259），+2.2048pp [1.5846, 2.8369]。同为无短答指令时 QDPT 减 LoRA-r8 为 -0.9746pp [-1.8612, -0.1412]，两者涨幅之差为 -0.5113pp [-1.3118, 0.2990]。固定模型的图像簇配对 95% 区间。

用户授权四组串行单次推理，AutoDL 正常退出（0）。复用原训练与基线。后端 lora，Qwen3-VL-4B-Instruct，模型 /root/autodl-tmp/model，数据 /root/autodl-tmp/dataset/pathVQA。对照在语言输入移除换行和 “Answer with only a short answer.”，temperature 0、上限 32 token、raw 全文评分、官方完整验证集保持一致。

权重 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r8_seed44_20260830/checkpoints/epoch_3`，原评估 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r8_seed44_20260830/eval_validation/epoch_3`。本次输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/lora_r8`，Windows 项目相对目录 `pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/lora_r8/`，含 reference/、原评分、新预测、paired_results.json 和 changed_answers.csv。新 summary SHA256 为 1dda5673f4ae34be46d781a65503133e83c8a1567fa9f2a3bc6a95cb0eab9844。

逐题检查 ID、图像、问题、参考、题型、解码状态、规范化及正确性，全量 6259 题/832 图。原版与去指令同时对齐 QDPT 实验七两组结果。共同按图像簇有放回重采样 10000 次，NumPy PCG64 seed42，按题目计权，百分位 95% CI。涨幅为去指令减原版，涨幅差为 QDPT 涨幅减本方法涨幅。子组与跨方法比较为探索性，未校正多重比较。

| 分组 | 题数 | 原版 % | 去指令 % | 差值 pp | 改对 / 改错 | 配对 95% CI |
|---|---:|---:|---:|---:|---:|---|
| overall | 6259 | 59.3386 | 61.5434 | +2.2048 | 241 / 103 | [1.5846, 2.8369] |
| yes_no | 3125 | 92.1920 | 92.6400 | +0.4480 | 57 / 43 | [-0.1638, 1.0910] |
| free_form | 3134 | 26.5795 | 30.5361 | +3.9566 | 184 / 60 | [2.8976, 5.0066] |
| how | 129 | 12.4031 | 13.9535 | +1.5504 | 3 / 1 | [-1.6260, 5.4688] |
| other | 14 | 21.4286 | 7.1429 | -14.2857 | 0 / 2 | [-46.1538, 0.0000] |
| what | 2548 | 19.7802 | 24.1366 | +4.3564 | 158 / 47 | [3.1876, 5.5578] |
| when | 13 | 7.6923 | 7.6923 | 0.0000 | 0 / 0 | [0.0000, 0.0000] |
| where | 409 | 75.3056 | 78.4841 | +3.1785 | 23 / 10 | [0.4890, 5.8824] |
| why | 21 | 4.7619 | 4.7619 | 0.0000 | 0 / 0 | [0.0000, 0.0000] |
| where_is_this | 232 | 77.1552 | 78.8793 | +1.7241 | 11 / 7 | [-1.7241, 5.1724] |
| other_where | 177 | 72.8814 | 77.9661 | +5.0847 | 12 / 3 | [1.1236, 9.6045] |
| excluding_template | 6027 | 58.6527 | 60.8761 | +2.2233 | 230 / 96 | [1.5985, 2.8626] |

规范化预测改变 1326 题。平均回答词数 1.3489 → 1.3855。新结果开放题题型宏平均 22.6952%，官方单模型 95% CI [60.0409, 62.9816]。原始模板的 QDPT 差距 -0.4633pp [-1.3283, 0.3867]。无提示时 QDPT 独占正确 258 题，LoRA-r8 独占正确 319 题。where_is_this 为指定模板，other_where 为剩余 where，excluding_template 为剔除该模板的全部问题。

## 2026-12-15 实验七对照 CoCoOp，qdpt7_cocoop_no_instruction_seed44_20261215

PathVQA Validation，seed44 固定 epoch3，仅移除短答指令。Overall 57.4053% → 59.6261%（3593 → 3732/6259），+2.2208pp [1.6239, 2.8335]。同为无短答指令时 QDPT 减 CoCoOp 为 +0.9426pp [0.1457, 1.7039]，两者涨幅之差为 -0.5272pp [-1.2612, 0.2298]。固定模型的图像簇配对 95% 区间。

用户授权四组串行单次推理，AutoDL 正常退出（0）。复用原训练与基线。后端 cocoop-style，Qwen3-VL-4B-Instruct，模型 /root/autodl-tmp/model，数据 /root/autodl-tmp/dataset/pathVQA。对照在语言输入移除换行和 “Answer with only a short answer.”，temperature 0、上限 32 token、raw 全文评分、官方完整验证集保持一致。

权重 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/cocoop/pathvqa_cocoop_style_p20_h160_seed44_20260909/checkpoints/epoch_3`，原评估 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/cocoop/pathvqa_cocoop_style_p20_h160_seed44_20260909/eval_validation/epoch_3`。本次输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/cocoop`，Windows 项目相对目录 `pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/cocoop/`，含 reference/、原评分、新预测、paired_results.json 和 changed_answers.csv。新 summary SHA256 为 5dca1fefed9c44dd8ad3681d06ae274a2a3fdab35371cef7eb56be21e523e02e。

逐题检查 ID、图像、问题、参考、题型、解码状态、规范化及正确性，全量 6259 题/832 图。原版与去指令同时对齐 QDPT 实验七两组结果。共同按图像簇有放回重采样 10000 次，NumPy PCG64 seed42，按题目计权，百分位 95% CI。涨幅为去指令减原版，涨幅差为 QDPT 涨幅减本方法涨幅。子组与跨方法比较为探索性，未校正多重比较。

| 分组 | 题数 | 原版 % | 去指令 % | 差值 pp | 改对 / 改错 | 配对 95% CI |
|---|---:|---:|---:|---:|---:|---|
| overall | 6259 | 57.4053 | 59.6261 | +2.2208 | 241 / 102 | [1.6239, 2.8335] |
| yes_no | 3125 | 89.8560 | 91.0400 | +1.1840 | 74 / 37 | [0.5390, 1.8484] |
| free_form | 3134 | 25.0479 | 28.3025 | +3.2546 | 167 / 65 | [2.2257, 4.3396] |
| how | 129 | 9.3023 | 9.3023 | 0.0000 | 2 / 2 | [-3.1746, 3.0534] |
| other | 14 | 14.2857 | 7.1429 | -7.1429 | 0 / 1 | [-23.0769, 0.0000] |
| what | 2548 | 20.9576 | 22.2920 | +1.3344 | 81 / 47 | [0.4346, 2.2380] |
| when | 13 | 0.0000 | 0.0000 | 0.0000 | 0 / 0 | [0.0000, 0.0000] |
| where | 409 | 57.7017 | 74.5721 | +16.8704 | 84 / 15 | [12.4694, 21.4634] |
| why | 21 | 4.7619 | 4.7619 | 0.0000 | 0 / 0 | [0.0000, 0.0000] |
| where_is_this | 232 | 57.7586 | 78.8793 | +21.1207 | 54 / 5 | [15.0862, 27.1552] |
| other_where | 177 | 57.6271 | 68.9266 | +11.2994 | 30 / 10 | [4.5198, 18.1818] |
| excluding_template | 6027 | 57.3917 | 58.8850 | +1.4933 | 187 / 97 | [0.9385, 2.0528] |

规范化预测改变 1175 题。平均回答词数 1.2908 → 1.4042。新结果开放题题型宏平均 19.6785%，官方单模型 95% CI [58.1132, 61.0748]。原始模板的 QDPT 差距 +1.4699pp [0.6132, 2.2850]。无提示时 QDPT 独占正确 299 题，CoCoOp 独占正确 240 题。where_is_this 为指定模板，other_where 为剩余 where，excluding_template 为剔除该模板的全部问题。

## 2026-12-15 实验七对照 LoRA-r2，qdpt7_lora_r2_no_instruction_seed44_20261215

PathVQA Validation，seed44 固定 epoch5，仅移除短答指令。Overall 57.1018% → 61.1120%（3574 → 3825/6259），+4.0102pp [3.2529, 4.7898]。同为无短答指令时 QDPT 减 LoRA-r2 为 -0.5432pp [-1.4180, 0.3167]，两者涨幅之差为 -2.3167pp [-3.2485, -1.4174]。固定模型的图像簇配对 95% 区间。

用户授权四组串行单次推理，AutoDL 正常退出（0）。复用原训练与基线。后端 lora，Qwen3-VL-4B-Instruct，模型 /root/autodl-tmp/model，数据 /root/autodl-tmp/dataset/pathVQA。对照在语言输入移除换行和 “Answer with only a short answer.”，temperature 0、上限 32 token、raw 全文评分、官方完整验证集保持一致。

权重 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1/checkpoints/epoch_5`，原评估 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1/eval_validation/epoch_5`。本次输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/lora_r2`，Windows 项目相对目录 `pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/lora_r2/`，含 reference/、原评分、新预测、paired_results.json 和 changed_answers.csv。新 summary SHA256 为 50493f082195779fb4ee8ce646cdbfde9e37f500c5c37124d68fa049cb1f899b。

逐题检查 ID、图像、问题、参考、题型、解码状态、规范化及正确性，全量 6259 题/832 图。原版与去指令同时对齐 QDPT 实验七两组结果。共同按图像簇有放回重采样 10000 次，NumPy PCG64 seed42，按题目计权，百分位 95% CI。涨幅为去指令减原版，涨幅差为 QDPT 涨幅减本方法涨幅。子组与跨方法比较为探索性，未校正多重比较。

| 分组 | 题数 | 原版 % | 去指令 % | 差值 pp | 改对 / 改错 | 配对 95% CI |
|---|---:|---:|---:|---:|---:|---|
| overall | 6259 | 57.1018 | 61.1120 | +4.0102 | 429 / 178 | [3.2529, 4.7898] |
| yes_no | 3125 | 88.8000 | 91.6160 | +2.8160 | 146 / 58 | [1.9231, 3.7049] |
| free_form | 3134 | 25.4946 | 30.6956 | +5.2010 | 283 / 120 | [3.9644, 6.4815] |
| how | 129 | 8.5271 | 13.1783 | +4.6512 | 7 / 1 | [0.0000, 10.6870] |
| other | 14 | 14.2857 | 7.1429 | -7.1429 | 0 / 1 | [-23.0769, 0.0000] |
| what | 2548 | 19.9765 | 24.4898 | +4.5133 | 227 / 112 | [3.1349, 5.8918] |
| when | 13 | 0.0000 | 7.6923 | +7.6923 | 1 / 0 | [0.0000, 25.0000] |
| where | 409 | 67.4817 | 77.7506 | +10.2689 | 48 / 6 | [6.8627, 13.6919] |
| why | 21 | 4.7619 | 4.7619 | 0.0000 | 0 / 0 | [0.0000, 0.0000] |
| where_is_this | 232 | 70.2586 | 79.7414 | +9.4828 | 26 / 4 | [5.1724, 14.2241] |
| other_where | 177 | 63.8418 | 75.1412 | +11.2994 | 22 / 2 | [6.2147, 16.4773] |
| excluding_template | 6027 | 56.5953 | 60.3949 | +3.7996 | 403 / 174 | [3.0392, 4.5864] |

规范化预测改变 1759 题。平均回答词数 1.2646 → 1.3799。新结果开放题题型宏平均 22.5026%，官方单模型 95% CI [59.5516, 62.5710]。原始模板的 QDPT 差距 +1.7734pp [0.8717, 2.6743]。无提示时 QDPT 独占正确 283 题，LoRA-r2 独占正确 317 题。where_is_this 为指定模板，other_where 为剩余 where，excluding_template 为剔除该模板的全部问题。

## 2026-12-15 实验七对照 Static P20，qdpt7_static_p20_no_instruction_seed44_20261215

PathVQA Validation，seed44 固定 epoch3，仅移除短答指令。Overall 54.8650% → 59.0829%（3434 → 3698/6259），+4.2179pp [3.4084, 4.9825]。同为无短答指令时 QDPT 减 Static P20 为 +1.4859pp [0.6520, 2.3070]，两者涨幅之差为 -2.5244pp [-3.4605, -1.5700]。固定模型的图像簇配对 95% 区间。

用户授权四组串行单次推理，AutoDL 正常退出（0）。复用原训练与基线。后端 prompt-tuning，Qwen3-VL-4B-Instruct，模型 /root/autodl-tmp/model，数据 /root/autodl-tmp/dataset/pathVQA。对照在语言输入移除换行和 “Answer with only a short answer.”，temperature 0、上限 32 token、raw 全文评分、官方完整验证集保持一致。

权重 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/prompt_tuning/pathvqa_prompt_tuning_len20_seed44_20260827/checkpoints/epoch_3`，原评估 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/prompt_tuning/pathvqa_prompt_tuning_len20_seed44_20260827/eval_validation/epoch_3`。本次输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/static_p20`，Windows 项目相对目录 `pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/static_p20/`，含 reference/、原评分、新预测、paired_results.json 和 changed_answers.csv。新 summary SHA256 为 1973052286849b4c83ceb956213f7b6588faa29c28f09af593c5a5a8460511eb。

逐题检查 ID、图像、问题、参考、题型、解码状态、规范化及正确性，全量 6259 题/832 图。原版与去指令同时对齐 QDPT 实验七两组结果。共同按图像簇有放回重采样 10000 次，NumPy PCG64 seed42，按题目计权，百分位 95% CI。涨幅为去指令减原版，涨幅差为 QDPT 涨幅减本方法涨幅。子组与跨方法比较为探索性，未校正多重比较。

| 分组 | 题数 | 原版 % | 去指令 % | 差值 pp | 改对 / 改错 | 配对 95% CI |
|---|---:|---:|---:|---:|---:|---|
| overall | 6259 | 54.8650 | 59.0829 | +4.2179 | 404 / 140 | [3.4084, 4.9825] |
| yes_no | 3125 | 89.5680 | 90.6880 | +1.1200 | 86 / 51 | [0.3739, 1.8466] |
| free_form | 3134 | 20.2616 | 27.5686 | +7.3070 | 318 / 89 | [5.8670, 8.7137] |
| how | 129 | 7.7519 | 9.3023 | +1.5504 | 2 / 0 | [0.0000, 3.8462] |
| other | 14 | 7.1429 | 7.1429 | 0.0000 | 0 / 0 | [0.0000, 0.0000] |
| what | 2548 | 15.4239 | 21.3501 | +5.9262 | 228 / 77 | [4.4272, 7.4088] |
| when | 13 | 0.0000 | 0.0000 | 0.0000 | 0 / 0 | [0.0000, 0.0000] |
| where | 409 | 56.4792 | 74.8166 | +18.3374 | 87 / 12 | [13.9364, 22.7384] |
| why | 21 | 0.0000 | 4.7619 | +4.7619 | 1 / 0 | [0.0000, 15.0000] |
| where_is_this | 232 | 54.3103 | 78.8793 | +24.5690 | 65 / 8 | [18.1034, 31.0345] |
| other_where | 177 | 59.3220 | 69.4915 | +10.1695 | 22 / 4 | [4.5455, 15.9091] |
| excluding_template | 6027 | 54.8863 | 58.3209 | +3.4345 | 339 / 132 | [2.6599, 4.1858] |

规范化预测改变 1708 题。平均回答词数 1.2521 → 1.3462。新结果开放题题型宏平均 19.5623%，官方单模型 95% CI [57.6162, 60.4959]。原始模板的 QDPT 差距 +4.0102pp [3.0916, 4.9155]。无提示时 QDPT 独占正确 333 题，Static P20 独占正确 240 题。where_is_this 为指定模板，other_where 为剩余 where，excluding_template 为剔除该模板的全部问题。

## 2026-12-15 阶段一完成，PathVQA V1 逐题答案监督 90/10，seed44

实验 `pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44`。PathVQA Validation，模型 seed44/data42，epoch5。对比相同提示条件下的原版 V1。有短答指令 58.8752% → 59.9936%（+1.1184pp，配对 95% CI [0.3781, 1.8627]），净增 70 题中 41 题来自 Where is this?。无指令 60.5688% → 60.9203%（+0.3515pp，[-0.3572, 1.0539]），判断题 +30、开放题 −8。单 seed，主要收益集中在带指令的高频问句。

用户在 AutoDL 运行 `bash run_stage1_pathvqa.sh`，提交 `cc21d752301c487efd4e8d625d5e047b27dc383f`，退出码 0。Qwen3-VL-4B-Instruct，split18，1,864,963 可训练参数，读写头均为 3e-4，batch 2、累积 16，五轮保存 3/4/5。原始问题、训练数据和模型结构保留。联合改动为屏蔽模板两侧换行，逐题正文 token 平均 CE × 0.9 加 im_end CE × 0.1，再按题平均。首 token 与正文其余 token 等权。首批答案长 1 和 3，正文 CE 9.707041，结束符 CE 1.771957，组合损失 8.913532。训练耗时 12225.53 s，训练损失 0.954943，损失定义已变。

服务器输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629/`。权重 `checkpoints/epoch_5`，主评估 `eval_validation/epoch_5`，补充评估 `eval_validation_no_instruction/epoch_5`。同一权重，temperature 0，max_new_tokens 32，raw。两次各 6259 题均成功。官方单组图像簇 95% CI 分别为 [58.4705, 61.4414]、[59.4835, 62.2901]，开放题题型宏平均分别为 19.6852%、19.2783%。两份 pathvqa_comparisons.json SHA256 依次为 `128ad1b987ddb5f76a12e657d5b4099a428af070ceffec6b70f499e037de53e5`、`d99171c74bd83b98c5fd30767810969b06b59fb7deb04dae5073e32c0f9c8f62`。

原版路径见 2026-12-15 实验七 QDPT 条目，两份原版 comparisons 与本地归档 SHA256 一致。四组按 question_id 对齐并检查图像、问题、参考、题型及正确性。下表原版 → 阶段一均为百分数。改对/改错按题计，差值为阶段一减原版，单位百分点。按图像簇配对有放回抽样 10000 次，NumPy PCG64 seed42，按题计权，百分位 95% CI，全体 832 图。子组探索性分析，未校正多重比较，区间限于固定权重。

| 分组 | 题数 | 有指令原版 → 阶段一 | 改对/改错 | 差值及区间 | 无指令原版 → 阶段一 | 改对/改错 | 差值及区间 |
|---|---:|---:|---:|---|---:|---:|---|
| Overall | 6259 | 58.8752 → 59.9936 | 311/241 | +1.1184 [0.3781, 1.8627] | 60.5688 → 60.9203 | 259/237 | +0.3515 [-0.3572, 1.0539] |
| Yes/No | 3125 | 90.6240 → 90.9760 | 119/108 | +0.3520 [-0.5390, 1.2260] | 91.6160 → 92.5760 | 117/87 | +0.9600 [0.0979, 1.8278] |
| Free-form | 3134 | 27.2176 → 29.1002 | 192/133 | +1.8826 [0.6145, 3.1172] | 29.6107 → 29.3555 | 142/150 | -0.2553 [-1.3862, 0.8741] |
| where | 409 | 64.3032 → 74.3276 | 63/22 | +10.0244 [5.8537, 14.3552] | 77.0171 → 75.7946 | 21/26 | -1.2225 [-4.4118, 1.9560] |
| what | 2548 | 22.6060 → 23.3516 | 125/106 | +0.7457 [-0.5134, 1.9798] | 23.2732 → 23.4301 | 119/115 | +0.1570 [-1.0811, 1.3796] |
| Where is this? | 232 | 60.7759 → 78.4483 | 51/10 | +17.6724 [11.2069, 23.7069] | 81.0345 → 81.0345 | 9/9 | 0.0000 [-3.4483, 3.4483] |
| 剔除 Where is this? | 6027 | 58.8021 → 59.2832 | 260/231 | +0.4812 [-0.2311, 1.2007] | 59.7810 → 60.1460 | 250/228 | +0.3650 [-0.3555, 1.0930] |
| 剔除该问句的开放题 | 2902 | 24.5348 → 25.1551 | 141/123 | +0.6203 [-0.5305, 1.8033] | 25.4997 → 25.2240 | 133/141 | -0.2757 [-1.4629, 0.9240] |
| What is present? | 1331 | 33.7340 → 35.0113 | 104/87 | +1.2772 | 34.7859 → 35.0113 | 94/91 | +0.2254 |
| What does this image show? | 590 | 13.3898 → 13.8983 | 13/10 | +0.5085 | 14.2373 → 14.0678 | 15/16 | -0.1695 |
| yes | 1712 | 91.7056 → 95.0935 | 80/22 | +3.3879 | 92.8154 → 93.3411 | 54/45 | +0.5257 |
| no | 1413 | 89.3135 → 85.9873 | 39/86 | -3.3263 | 90.1628 → 91.6490 | 63/42 | +1.4862 |
| Where is this? 且参考为 oral | 61 | 54.0984 → 95.0820 | 25/0 | +40.9836 | 98.3607 → 95.0820 | 1/3 | -3.2787 |
| 开放题参考 1 词 | 1733 | 43.1621 → 45.7588 | 160/115 | +2.5967 | 46.1050 → 45.4126 | 110/122 | -0.6924 |
| 开放题参考 2 词 | 532 | 14.4737 → 17.1053 | 27/13 | +2.6316 | 18.9850 → 20.3008 | 26/19 | +1.3158 |
| 开放题参考 ≥3 词 | 869 | 3.2221 → 3.2221 | 5/5 | 0.0000 | 3.2221 → 2.8769 | 6/9 | -0.3452 |
| why | 21 | 4.7619 → 4.7619 | 0/0 | 0.0000 | 4.7619 → 0.0000 | 0/1 | -4.7619 |
| how | 129 | 7.7519 → 8.5271 | 4/3 | +0.7752 | 13.1783 → 9.3023 | 2/7 | -3.8760 |
| when | 13 | 7.6923 → 0.0000 | 0/1 | -7.6923 | 7.6923 → 0.0000 | 0/1 | -7.6923 |
| other | 14 | 14.2857 → 7.1429 | 0/1 | -7.1429 | 7.1429 → 7.1429 | 0/0 | 0.0000 |

阶段一内部去指令净增 58 题，+0.9267pp [0.3854, 1.4722]。原版为 +1.6936pp。两者去指令增益差 −0.7669pp [−1.5490, 0.0000]。剔除 Where is this? 后增益差 −0.1161pp [−0.8733, 0.6355]。三个及以上英文单词的开放题共 869 道，原版两种协议各对 28，阶段一分别为 28 和 25。

## 2026-12-15 阶段二 B1 完成，PathVQA 读 3e-4 写 1e-4，seed44

实验 `pathvqa_v1_b1_answer90_stop10_read3e4_write1e4_5ep_seed44`。B1 对阶段一，PathVQA Validation seed44 固定 epoch5。只把写入头基础 LR 从 3e-4 降至 1e-4。带指令 59.9936% → 59.0350%（−0.9586pp，配对 95% CI [−1.7004, −0.2023]），无指令 60.9203% → 60.1054%（−0.8148pp，[−1.5007, −0.1290]）。分别少对 60、51 题。保留阶段一作为当前对照。

用户启动 `bash run_stage2_b1_pathvqa.sh`，提交 `d91a336af1ab7389338085b582c344feb7855acd`，stage=completed，退出码 0。正式 split18，1,864,963 可训练参数，model44/data42，从头训练五轮保存 3/4/5。训练报告比对已核实逐题正文 90% 与 im_end 10%、batch2 累积16、warmup 3% 线性、AdamW、全局 clip 1、读头 value_projection 3e-4 及其余优化器配置相同，仅 prefix_output 变更。耗时 12116.25 s，平均训练损失 1.004900（阶段一 0.954943）。

服务器 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段二/B1/pathvqa_v1_b1_answer90_stop10_read3e4_write1e4_5ep_seed44_20261215_164754_14635/`，权重 `checkpoints/epoch_5`，两组为 `eval_validation/epoch_5`、`eval_validation_no_instruction/epoch_5`。temperature 0、32 token、raw、完整 Validation，逐题状态均正常。两份 pathvqa_comparisons.json SHA256 顺次为 `e3d3656f765c220c7613bbf1fb588306b6a49cc2c881d20ff4c066054feb7ae8` 与 `1b012aec18ea49c39f1fc3411ad25f023377979be951154e77ed0f2512db7a63`。官方单模型图像簇 95% CI 分别为 [57.6167, 60.4143]、[58.6179, 61.5025]，开放题型宏平均 17.2249% 和 19.7112%。

对照路径和哈希见阶段一完成记录，已核对。四组按题号对齐图像、问题、参考和题型，检查规范化判分和总分。表中阶段一 → B1 为百分数，差值为 B1 减阶段一（百分点），按图像簇配对有放回抽样 10000 次，NumPy PCG64 seed42，按题计权，百分位区间。6259 题、832 图，固定权重，子组探索性且未校正多重比较。Excluding template 指剔除 Where is this?，词数按规范化开放题参考的空白分词。

| 分组 | 题数 | 带指令 % | 改对/改错 | 差值及 95% CI | 无指令 % | 改对/改错 | 差值及 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Overall | 6259 | 59.9936 → 59.0350 | 231/291 | -0.9586 [-1.7004, -0.2023] | 60.9203 → 60.1054 | 181/232 | -0.8148 [-1.5007, -0.129] |
| Yes/No | 3125 | 90.9760 → 90.7840 | 99/105 | -0.1920 [-1.0794, 0.6792] | 92.5760 → 91.8400 | 72/95 | -0.7360 [-1.538, 0.0636] |
| Free-form | 3134 | 29.1002 → 27.3772 | 132/186 | -1.7230 [-2.9236, -0.5476] | 29.3555 → 28.4620 | 109/137 | -0.8934 [-2.0253, 0.2144] |
| what | 2548 | 23.3516 → 22.6845 | 116/133 | -0.6672 [-1.9678, 0.6545] | 23.4301 → 22.4882 | 86/110 | -0.9419 [-2.179, 0.3199] |
| where | 409 | 74.3276 → 65.7702 | 15/50 | -8.5575 [-12.2549, -4.8662] | 75.7946 → 74.5721 | 18/23 | -1.2225 [-4.3902, 1.7157] |
| Where is this? | 232 | 78.4483 → 70.6897 | 10/28 | -7.7586 [-12.931, -3.0172] | 81.0345 → 78.4483 | 7/13 | -2.5862 [-6.4655, 1.2931] |
| Excluding template | 6027 | 59.2832 → 58.5864 | 221/263 | -0.6969 [-1.4476, 0.0522] | 60.1460 → 59.3994 | 174/219 | -0.7466 [-1.4355, -0.0646] |
| What is present? | 1331 | 35.0113 → 34.1097 | 95/107 | -0.9016 [-3.2235, 1.3384] | 35.0113 → 34.1848 | 71/82 | -0.8264 [-2.9772, 1.2669] |
| how | 129 | 8.5271 → 7.7519 | 1/2 | -0.7752 | 9.3023 → 9.3023 | 4/4 | 0.0000 |
| when | 13 | 0.0000 → 0.0000 | 0/0 | 0.0000 | 0.0000 → 0.0000 | 0/0 | 0.0000 |
| other | 14 | 7.1429 → 7.1429 | 0/0 | 0.0000 | 7.1429 → 7.1429 | 0/0 | 0.0000 |
| why | 21 | 4.7619 → 0.0000 | 0/1 | -4.7619 | 0.0000 → 4.7619 | 1/0 | 4.7619 |
| oral in where | 61 | 95.0820 → 90.1639 | 2/5 | -4.9180 | 95.0820 → 95.0820 | 2/2 | 0.0000 |
| What does this image show? | 590 | 13.8983 → 12.5424 | 11/19 | -1.3559 | 14.0678 → 13.3898 | 12/16 | -0.6780 |
| Yes | 1712 | 95.0935 → 93.4579 | 25/53 | -1.6355 | 93.3411 → 92.6986 | 39/50 | -0.6425 |
| No | 1413 | 85.9873 → 87.5442 | 74/52 | 1.5570 | 91.6490 → 90.7997 | 33/45 | -0.8493 |
| 1 word | 1733 | 45.7588 → 42.7582 | 101/153 | -3.0006 | 45.4126 → 43.8546 | 83/110 | -1.5580 |
| 2 words | 532 | 17.1053 → 17.8571 | 22/18 | 0.7519 | 20.3008 → 19.9248 | 17/19 | -0.3759 |
| 3+ words | 869 | 3.2221 → 2.5316 | 9/15 | -0.6904 | 2.8769 → 2.9919 | 9/8 | 0.1151 |

B1 内部去掉指令净增 67 题，+1.0705pp [0.5456, 1.5998]。带指令开放题净少 54 题，其中 where 少 35 题。去除 Where is this? 后两种协议各少 42、45 题。

阶段一和 B1 的 v1_diagnostics.jsonl 各 154 条，逐条计算写入头裁剪后梯度平方范数除以全部八个优化器组的梯度平方范数之和，再取中位数，84.00% → 98.25%。八组总范数超过 0.999 的记录 81 → 145 条。第 5 轮各 31 条的中位数，condition RMS 2.8562 → 5.6593，动态偏移 RMS 1.5373 → 1.2420，写头裁剪后梯度范数 0.87147 → 0.98164，读头 0.13202 → 0.03564。仅描述梯度与激活，AdamW 实际更新量及其他种子表现待验证。

## 2026-12-16 阶段二 B2 完成，PathVQA 读 1e-4 写 3e-4，seed44

实验 `pathvqa_v1_b2_answer90_stop10_read1e4_write3e4_5ep_seed44`。B2 对阶段一，PathVQA Validation seed44 固定 epoch5。只把三路 value_blocks 的基础 LR 从 3e-4 降至 1e-4。带指令 59.9936% → 58.4438%（−1.5498pp，配对 95% CI [−2.3122, −0.8108]），无指令 60.9203% → 60.1534%（−0.7669pp，[−1.4720, −0.0936]）。分别少对 97、48 题。带指令时参考为 oral 的题少对 57 题。阶段一仍为三种读写 LR 组合中两项成绩最高者。

用户启动 `bash run_stage2_b2_pathvqa.sh --shutdown`，提交 `72d75a14d9596aa604ce3a0621fbdd4281965dd7`，2026-12-16 01:02:59 +08:00 stage=completed，exit_code=0，关机请求同秒发出，shutdown_exit_code=0。V1 split18，1,864,963 可训练参数，model44/data42，五轮保存 3/4/5。核对两份训练报告，逐题正文 90% 和 im_end 10%、batch2 累积16、warmup 3% 线性、AdamW、全局 clip 1、写头 prefix_output 3e-4 及其余优化器配置一致。训练耗时 12196.30 s，平均训练损失 0.986784。

服务器 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段二/B2/pathvqa_v1_b2_answer90_stop10_read1e4_write3e4_5ep_seed44_20261215_211410_22117/`，权重 `checkpoints/epoch_5`，两组各 6259 题状态均正常，`eval_validation/epoch_5` 与 `eval_validation_no_instruction/epoch_5`。temperature 0、32 token、raw。两份 pathvqa_comparisons.json SHA256 分别为 `1f8e9053089a202809ad695f1b5a423121fa373bcfa458549a0adfbd8394f98b` 和 `3d5e5cbadc8ca290d0fac06f5aa9c217169b4a452e170ddea5b4329e20b04569`。官方单模型图像簇 95% CI 分别为 [57.0337, 59.7888]、[58.6633, 61.5705]，开放题型宏平均分别 17.6760% 和 19.9504%。

阶段一和 B1 的路径及哈希见各自记录，已核对。六份预测按题号核对图像、问题、参考、题型及判分。下表为阶段一 → B2 准确率，差值为 B2 减阶段一（百分点），按图像簇配对有放回抽样 10000 次，NumPy PCG64 seed42，按题计权，百分位 95% CI。全体 6259 题/832 图，固定权重。子组为探索性分析，未校正多重比较。Excluding both 剔除 Where is this? 和 What is present? 两个模板，词数按开放题规范化参考空白分词。

| 分组 | 题数 | 带指令 % | 改对/改错 | 差值及 95% CI | 无指令 % | 改对/改错 | 差值及 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Overall | 6259 | 59.9936 → 58.4438 | 218/315 | -1.5498 [-2.3122, -0.8108] | 60.9203 → 60.1534 | 178/226 | -0.7669 [-1.472, -0.0936] |
| Yes/No | 3125 | 90.9760 → 91.6480 | 106/85 | 0.6720 [-0.1908, 1.5142] | 92.5760 → 92.0640 | 67/83 | -0.5120 [-1.2464, 0.2222] |
| Free-form | 3134 | 29.1002 → 25.3350 | 112/230 | -3.7652 [-5.0208, -2.5127] | 29.3555 → 28.3344 | 111/143 | -1.0211 [-2.1999, 0.1264] |
| what | 2548 | 23.3516 → 19.9372 | 92/179 | -3.4144 [-4.7204, -2.1201] | 23.4301 → 22.3312 | 90/118 | -1.0989 [-2.3502, 0.1589] |
| where | 409 | 74.3276 → 67.2372 | 20/49 | -7.0905 [-11.0294, -3.1785] | 75.7946 → 73.8386 | 15/23 | -1.9560 [-4.902, 0.978] |
| Where is this? | 232 | 78.4483 → 67.6724 | 8/33 | -10.7759 [-15.9483, -5.6034] | 81.0345 → 77.5862 | 5/13 | -3.4483 [-7.3276, 0] |
| What is present? | 1331 | 35.0113 → 28.7002 | 75/159 | -6.3110 [-8.6291, -4.055] | 35.0113 → 33.2832 | 71/94 | -1.7280 [-3.9321, 0.4441] |
| Excluding both | 4696 | 66.1627 → 66.4182 | 135/123 | 0.2555 [-0.3942, 0.8831] | 67.2700 → 66.9080 | 102/119 | -0.3620 [-0.9534, 0.2155] |
| how | 129 | 8.5271 → 6.9767 | 0/2 | -1.5504 | 9.3023 → 11.6279 | 5/2 | 2.3256 |
| when | 13 | 0.0000 → 0.0000 | 0/0 | 0.0000 | 0.0000 → 0.0000 | 0/0 | 0.0000 |
| other | 14 | 7.1429 → 7.1429 | 0/0 | 0.0000 | 7.1429 → 7.1429 | 0/0 | 0.0000 |
| why | 21 | 4.7619 → 4.7619 | 0/0 | 0.0000 | 0.0000 → 4.7619 | 1/0 | 4.7619 |
| What does this image show? | 590 | 13.8983 → 14.0678 | 14/13 | 0.1695 | 14.0678 → 14.2373 | 15/14 | 0.1695 |
| Yes | 1712 | 95.0935 → 93.8668 | 32/53 | -1.2266 | 93.3411 → 93.5748 | 40/36 | 0.2336 |
| No | 1413 | 85.9873 → 88.9597 | 74/32 | 2.9724 | 91.6490 → 90.2335 | 27/47 | -1.4154 |
| 1 word | 1733 | 45.7588 → 39.7576 | 94/198 | -6.0012 | 45.4126 → 44.2585 | 93/113 | -1.1541 |
| 2 words | 532 | 17.1053 → 15.7895 | 14/21 | -1.3158 | 20.3008 → 18.2331 | 14/25 | -2.0677 |
| 3+ words | 869 | 3.2221 → 2.4166 | 4/11 | -0.8055 | 2.8769 → 2.7618 | 4/5 | -0.1151 |

B2 内部去指令净增 107 题，+1.7095pp [1.1268, 2.3040]。相对阶段一去指令增益的变化为 +0.7829pp [−0.0158, 1.5909]。B2 减 B1 带指令 −0.5911pp [−1.3954, 0.1936]，无指令 +0.0479pp [−0.6369, 0.7189]。

参考为 oral 共 117 条。带指令阶段一 → B2 为 104 → 47，无指令 107 → 109。带指令 What is present? 的 oral 为 46 → 8，Where is this? 的 oral 为 58 → 39。两问句合计净损失 109 题，其余 4696 题净增 12。

每组 v1_diagnostics.jsonl 154 条。写头裁剪后梯度平方范数占八组总平方范数的逐条比例中位数，阶段一 84.00%，B1 98.25%，B2 70.27%。总范数超过 0.999 的记录依次 81、145、37 条。第五轮各 31 条，阶段一 → B2 中位数，condition RMS 2.8562 → 1.7847，offset RMS 1.5373 → 1.3166，写头裁剪后梯度范数 0.87147 → 0.70902，读头 0.13202 → 0.25580。梯度占比仅为诊断量，未测量实际参数更新。

## 2026-12-17 阶段一 C1 完成，PathVQA Q/K 归一化与逐层可学习缩放

实验 `pathvqa_v1_c1_cosine_qk_answer90_stop10_lr3e4_5ep_seed44`，提交 6ab31b19435520d05c0098255f549b2e1f5249e2。用户运行 run_stage1_c1_pathvqa.sh，stage=completed，exit_code=0。固定 seed44/data42、epoch5 Validation。C1 对阶段一带指令 59.9936% → 59.6261%（−0.3675pp，配对 95% CI [−1.1716, 0.4497]），无指令 60.9203% → 60.9043%（−0.0160pp，[−0.7575, 0.7227]）。带指令判断题净增 38，开放题净减 61，其中 What is present? 净减 53。保留阶段一原始点积作为后续结构对照。

路径 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/C1/pathvqa_v1_c1_cosine_qk_answer90_stop10_lr3e4_5ep_seed44_20261217_100333_1415/`。第 3/4/5 轮保存，checkpoints/epoch_5 对应 eval_validation/epoch_5 和 eval_validation_no_instruction/epoch_5。两份 pathvqa_comparisons.json SHA256 依次 d83d3628fa7b3a1eeae9eae0b5c0000e52c335f0cffc36ed3db5605b2d394fc6 和 4dbd32427ba72d287138688312df3953e0d3772623ab487ce7cd1099298cfe67。对照 20261215_123545_7629 两份哈希与阶段一记录一致。四份逐题核对 question_id、图像、问题、参考、题型及答案类型。均为 raw，temperature 0，最多 32 token，6259 题/832 图。按图像簇配对有放回抽样 10000 次，NumPy default_rng(42)，按题计权，百分位 95% CI。区间限于固定模型，子组探索性。

保留 split18、逐题 90/10、修正累积、读写头 3e-4、batch2 累积16，改为投影 Q/K L2 归一化与三层独立可学习余弦缩放。新增 3 个 log_scale，LR 1e-3，初值对应 √128，上限 100，合计 1,864,966 参数。训练 13455.7302 秒，峰值 23095116800 bytes，训练损失从对照 0.954943 降到 0.927913。

| 组 | 带指令 C1 % | 改对/改错 | Δpp [95% CI] | 无指令 C1 % | 改对/改错 | Δpp [95% CI] |
|---|---:|---:|---|---:|---:|---|
| Overall |59.6261|292/315|−0.3675 [−1.1716,0.4497]|60.9043|242/243|−0.0160 [−0.7575,0.7227]|
| Yes/No |92.1920|122/84|+1.2160 [0.3195,2.0995]|92.4800|84/87|−0.0960 [−0.9018,0.7157]|
| Free-form |27.1538|170/231|−1.9464 [−3.2548,−0.5980]|29.4193|158/156|+0.0638 [−1.1878,1.3040]|
| what |21.3893|141/191|−1.9623 [−3.3905,−0.4883]|23.6264|131/126|+0.1962 [−1.1643,1.6039]|
| where |71.1491|26/39|−3.1785 [−7.1078,0.7353]|74.5721|22/27|−1.2225 [−4.6229,2.1898]|
| What is present? |31.0293|114/167|−3.9820 [−6.6187,−1.5139]|35.6875|109/100|+0.6762 [−1.7164,2.9862]|

两协议 how 10.0775、other 7.1429、when 0、why 4.7619。开放题型宏均值 19.0868/20.0301。官方 Overall 区间 [58.2003,61.0654]/[59.5149,62.2930]。C1 去指令净增 80 题，+1.2782pp [0.7871,1.7774]，其中 What is present? 413→475。去指令增益相对对照 +0.3515pp [−0.4031,1.0856]。带指令该问句中原来正确改错的原始输出包括 hematologic → spleen 14 题、hepatobiliary → liver 13 题、cardiovascular → vasculature 10 题。参考 oral 全部 117 题带指令 104→110，无指令 107→109。

每组 v1_diagnostics.jsonl 154 条，第五轮各 31 条采样中位数。按 5/11/17 顺序，patch 归一化熵 .8452/.8867/.8219 → .4393/.4212/.6023，合并最大概率 .0492/.0257/.0387 → .2772/.2717/.1367，层门控 .3181/.5179/.2739 → .2816/.3877/.3236。C1 最终缩放 13.46535/13.66839/12.68109，投影 Q/K 范数中位数 1.4364/1.2592/1.2486 和 6.9131/7.3229/7.3147。裁剪后 maps 梯度 .11685→.51252，question_context .03425→.10473，prefix_output .87147→.67442。condition RMS 2.85622→2.52272，offset RMS 1.53734→1.28967。训练采样显示分布更集中，定位质量和因果关系待验证。

## 2026-12-18 PathVQA D1、D2、D3 写入头串行实验完成

用户授权单次 `bash run_stage1_d_pathvqa.sh --shutdown`，提交 27f994bf6181f78dcd6cd0347db66055b91e65bc。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/D/20261217_162406_11245/。北京时间 2026-12-17 16:24:06 启动，D1 20:49:59、D2 次日 01:18:45、D3 次日 05:40:18 完成。套件和三组均 exit_code=0，05:40:18 关机命令返回 0。只读 SSH 核对日志及 CPU 统计，无新增推理。

训练均为 PathVQA model seed44/data42，split18、原始点积、三套独立 LN、逐题 90/10、修正累积、batch2×16、读写投影与新增头 LR 3e-4，五轮保存 3/4/5。对照阶段一 `pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629`。固定 checkpoints/epoch_5，带短答指令及无指令分别对应 eval_validation/epoch_5、eval_validation_no_instruction/epoch_5 的 pathvqa_summary.json 和 pathvqa_comparisons.json。均为 Validation、raw、temperature 0、32 tokens。8 份判分逐题核对 ID、图像、问题、参考、类型与总分，6259 题，832 图。分组内按图像簇配对有放回抽样 10000 次，NumPy default_rng(42)，按题计权，百分位 95% CI。对子组探索未校正多重比较，固定权重的区间不涵盖种子差异。

### D1 共享96 + 私有32，激活后共享加权求和、私有拼接

`pathvqa_v1_d1_answer90_stop10_lr3e4_5ep_seed44`，输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/D/20261217_162406_11245/d1/`。参数 1864963，训练 13491.9797 秒，train_loss 0.9450221661823551，峰值 23078309376 bytes。

|指令|Overall % [官方 CI]|Yes/No|Free-form|how|other|what|when|where|why|开放宏平均|
|---|---|---|---|---|---|---|---|---|---|---|
|有|59.8019 [58.365,61.1962]|91.648|28.0472|10.0775|7.1429|22.4097|0|71.8826|0|18.5854|
|无|60.9522 [59.5125,62.388]|92.288|29.7064|10.0775|0|23.7441|0|76.2836|4.7619|19.1445|

|相对阶段一|题数|带指令正确|改对/改错，Δpp [CI]|无指令正确|改对/改错，Δpp [CI]|
|---|---:|---:|---|---:|---|
|Overall|6259|3743|241/253，-0.1917 [-0.9137, 0.5369]|3815|203/201，0.032 [-0.6631, 0.7297]|
|Yes/No|3125|2864|107/86，0.672 [-0.1912, 1.5123]|2884|77/86，-0.288 [-1.0828, 0.4826]|
|Free-form|3134|879|134/167，-1.053 [-2.1942, 0.0962]|931|126/115，0.351 [-0.758, 1.4362]|
|what|2548|571|111/135，-0.9419 [-2.1958, 0.3472]|605|98/90，0.314 [-0.8939, 1.5268]|
|where|409|294|19/29，-2.445 [-5.8398, 0.7353]|312|24/22，0.489 [-2.6895, 3.6675]|
|What is present?|1331|441|95/120，-1.8783 [-4.1829, 0.3128]|475|81/72，0.6762 [-1.4201, 2.8261]|
|Where is this?|232|172|9/19，-4.3103 [-8.6207, 0]|187|12/13，-0.431 [-4.7414, 3.8793]|
|其余题|4696|3130|137/114，0.4898 [-0.1704, 1.138]|3153|110/116，-0.1278 [-0.7394, 0.4808]|
|其余开放题|1573|266|30/28，0.1271 [-0.9127, 1.1727]|269|33/30，0.1907 [-0.8032, 1.2005]|
|参考 oral|117|99|3/8，-4.2735 [-9.6491, 0.8696]|110|3/0，2.5641 [0, 5.8824]|

本组去指令改对/改错，Δpp [CI] 为 163/91，1.1503 [0.6516, 1.656]。两份判分 SHA256 依次为 43c377967c8bdec31ec146995ae4af9e4a9e550d4ab0125e5a13a30ac8365972 和 dc0073279044db0535335b57b84059c01df7b240654f1b95fa94e6433c7e6e25。

训练诊断共 154 条，按 epoch 分组的 5/11/17 门控均值依次为 [[0.216,0.436,0.348],[0.195,0.442,0.363],[0.159,0.518,0.322],[0.158,0.485,0.356],[0.172,0.46,0.368]]。第五轮 31 条采样中位数如下，梯度为全局裁剪后。

```json
{
  "question_context_grad_norm": 0.019029,
  "maps_grad_norm": 0.157078,
  "prefix_output_grad_norm": 0.808978,
  "map5_entropy_norm": 0.50345,
  "layer5_weight": 0.181096,
  "summary_cos_5_11": 0.912287,
  "map11_entropy_norm": 0.744753,
  "layer11_weight": 0.524433,
  "summary_cos_5_17": 0.883842,
  "summary_cos_11_17": 0.929853,
  "map17_entropy_norm": 0.673986,
  "layer17_weight": 0.334825,
  "shared_output_norm": 39.437569,
  "private_output_norm": 45.07856,
  "shared_private_cosine": 0.676427,
  "condition_rms": 2.813408,
  "offset_rms": 1.607386,
  "optimizer_value_projection_grad_norm_post_clip": 0.146259
}
```

### D2 V1 ReLU 后 192→32→192 GELU 残差，末层零初始化

`pathvqa_v1_d2_answer90_stop10_lr3e4_5ep_seed44`，输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/D/20261217_162406_11245/d2/`。参数 1877475，训练 13706.3699 秒，train_loss 0.9595323556419311，峰值 23078508032 bytes。

|指令|Overall % [官方 CI]|Yes/No|Free-form|how|other|what|when|where|why|开放宏平均|
|---|---|---|---|---|---|---|---|---|---|---|
|有|59.5622 [58.1132,61.024]|92.16|27.0581|10.0775|7.1429|22.292|0|64.7922|4.7619|18.1777|
|无|61.0641 [59.5432,62.4876]|92.448|29.7703|10.8527|7.1429|23.5871|0|77.2616|4.7619|20.601|

|相对阶段一|题数|带指令正确|改对/改错，Δpp [CI]|无指令正确|改对/改错，Δpp [CI]|
|---|---:|---:|---|---:|---|
|Overall|6259|3728|257/284，-0.4314 [-1.1681, 0.3115]|3822|225/216，0.1438 [-0.5248, 0.8357]|
|Yes/No|3125|2880|121/84，1.184 [0.2845, 2.092]|2889|83/87，-0.128 [-0.9294, 0.6788]|
|Free-form|3134|848|136/200，-2.0421 [-3.2431, -0.8472]|933|142/129，0.4148 [-0.6718, 1.4852]|
|what|2548|568|116/143，-1.0597 [-2.3911, 0.2362]|601|110/106，0.157 [-1.0404, 1.3574]|
|where|409|265|17/56，-9.5355 [-13.4804, -5.6235]|316|27/21，1.467 [-1.7157, 4.878]|
|What is present?|1331|444|102/124，-1.6529 [-4.0374, 0.6677]|475|91/82，0.6762 [-1.44, 2.8031]|
|Where is this?|232|170|10/22，-5.1724 [-9.9138, -0.431]|193|14/9，2.1552 [-1.7241, 6.0345]|
|其余题|4696|3114|145/138，0.1491 [-0.5731, 0.8556]|3154|120/125，-0.1065 [-0.7236, 0.5289]|
|其余开放题|1573|234|24/54，-1.9072 [-3.0915, -0.7687]|265|37/38，-0.0636 [-1.153, 1.0081]|
|参考 oral|117|91|3/16，-11.1111 [-17.3913, -5.0847]|108|4/3，0.8547 [-3.5088, 5.1724]|

本组去指令改对/改错，Δpp [CI] 为 198/104，1.5018 [0.938, 2.0527]。两份判分 SHA256 依次为 2732eddb2a1836265b8129d5ed877ebab9c1d4d484849d38eca711e4873a768c 和 b9c6190dd64f0471f29df4e87a9bf4e7162f709c14f863c04d3c82c4f90d664e。

训练诊断共 154 条，按 epoch 分组的 5/11/17 门控均值依次为 [[0.239,0.423,0.338],[0.165,0.402,0.434],[0.167,0.461,0.372],[0.185,0.417,0.398],[0.179,0.397,0.424]]。第五轮 31 条采样中位数如下，梯度为全局裁剪后。

```json
{
  "question_context_grad_norm": 0.039553,
  "maps_grad_norm": 0.149119,
  "prefix_output_grad_norm": 0.815366,
  "interaction_grad_norm": 0.095736,
  "map5_entropy_norm": 0.617591,
  "layer5_weight": 0.187328,
  "summary_cos_5_11": 0.924304,
  "map11_entropy_norm": 0.717897,
  "layer11_weight": 0.436891,
  "summary_cos_5_17": 0.897943,
  "summary_cos_11_17": 0.904127,
  "map17_entropy_norm": 0.758713,
  "layer17_weight": 0.408323,
  "interaction_rms": 0.293326,
  "condition_rms": 3.118721,
  "offset_rms": 1.270792,
  "optimizer_value_projection_grad_norm_post_clip": 0.129673
}
```

### D3 共享160 + 三路私有 Rank16 残差，零初始化上投影，激活后加权和

`pathvqa_v1_d3_answer90_stop10_lr3e4_5ep_seed44`，输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/D/20261217_162406_11245/d3/`。参数 1831683，训练 13408.3375 秒，train_loss 0.9569106705208135，峰值 23076282368 bytes。

|指令|Overall % [官方 CI]|Yes/No|Free-form|how|other|what|when|where|why|开放宏平均|
|---|---|---|---|---|---|---|---|---|---|---|
|有|58.6835 [57.2264,60.0598]|91.168|26.2923|8.5271|7.1429|21.6641|0|63.3252|4.7619|17.5702|
|无|60.2492 [58.7843,61.6836]|91.84|28.7492|9.3023|7.1429|22.6845|7.6923|75.3056|4.7619|21.1483|

|相对阶段一|题数|带指令正确|改对/改错，Δpp [CI]|无指令正确|改对/改错，Δpp [CI]|
|---|---:|---:|---|---:|---|
|Overall|6259|3673|265/347，-1.3101 [-2.1492, -0.5024]|3771|200/242，-0.671 [-1.3697, 0.0479]|
|Yes/No|3125|2849|113/107，0.192 [-0.7004, 1.0922]|2870|78/101，-0.736 [-1.5275, 0.0632]|
|Free-form|3134|824|152/240，-2.8079 [-4.1866, -1.4855]|901|122/141，-0.6063 [-1.7453, 0.5445]|
|what|2548|552|128/171，-1.6876 [-3.0818, -0.2812]|578|96/115，-0.7457 [-1.9768, 0.5096]|
|where|409|259|22/67，-11.0024 [-15.4034, -6.6176]|308|19/21，-0.489 [-3.4314, 2.451]|
|What is present?|1331|427|110/149，-2.9301 [-5.4869, -0.4402]|455|78/89，-0.8264 [-3.003, 1.3709]|
|Where is this?|232|147|10/45，-15.0862 [-21.1207, -9.472]|186|8/10，-0.8621 [-4.3103, 2.5862]|
|其余题|4696|3099|145/153，-0.1704 [-0.8842, 0.5499]|3130|114/143，-0.6175 [-1.2516, 0.0213]|
|其余开放题|1573|250|32/46，-0.89 [-2.0258, 0.2447]|260|36/42，-0.3814 [-1.5171, 0.7787]|
|参考 oral|117|62|0/42，-35.8974 [-46.6102, -25.2174]|107|2/2，0 [-3.4188, 3.4188]|

本组去指令改对/改错，Δpp [CI] 为 203/105，1.5657 [0.9998, 2.1483]。两份判分 SHA256 依次为 dee8119510b4bc8bf7fc9a87e1123532588f8e4b449440a00c8257e79caebf20 和 bc10dc4015a0f35fbb0c64286c894abe4949578007cb2852005142587d71c15a。

训练诊断共 154 条，按 epoch 分组的 5/11/17 门控均值依次为 [[0.212,0.345,0.443],[0.111,0.23,0.658],[0.069,0.16,0.771],[0.073,0.176,0.751],[0.071,0.187,0.742]]。第五轮 31 条采样中位数如下，梯度为全局裁剪后。

```json
{
  "question_context_grad_norm": 0.011387,
  "maps_grad_norm": 0.140325,
  "prefix_output_grad_norm": 0.871778,
  "map5_entropy_norm": 0.525131,
  "layer5_weight": 0.070244,
  "summary_cos_5_11": 0.892736,
  "map11_entropy_norm": 0.564442,
  "layer11_weight": 0.173084,
  "summary_cos_5_17": 0.887233,
  "summary_cos_11_17": 0.933281,
  "map17_entropy_norm": 0.622336,
  "layer17_weight": 0.758765,
  "layer5_residual_ratio": 0.097989,
  "layer11_residual_ratio": 0.112835,
  "layer17_residual_ratio": 0.120327,
  "condition_rms": 3.56765,
  "offset_rms": 1.435349,
  "optimizer_value_projection_grad_norm_post_clip": 0.14195
}
```

D2 带指令 where 比阶段一少对 39 题。19 题错误原始输出恰好比参考少一个 system，endocrine 13 题、female reproductive 6 题，去指令全部转对；其余七份 where 均无仅差此后缀的错误。按原判分保留。D2 无指令两高频问句净增 14 题，其余净减 5 题。D3 带指令参考 oral 的题净减 42。D1/D2 两种协议 Overall 配对区间均跨零，D3 带指令明确下降。保留阶段一为基线。

## 2026-12-18 PathVQA 共享 Value 诊断完成

`value_audit_seed44_epoch5`，带短答指令 Validation，seed44/data42，固定第五轮。V1、C1、D1、D2 依次为正常 60.0895/59.6261/59.8019/59.5622%，纯全局 58.7154/56.6225/58.7314/58.6356%，纯增量 55.9355/55.9674/55.8556/55.5840%，两倍增量 59.1948/58.8113/59.1788/58.8273%。12 个相对当次正常读取的 Overall 配对区间均在零下。去均值后跨层余弦下降，同图异问增量方向中位数仍接近。全局共同项解释部分表征相似性，冗余导致性能受限的假设待验证。V1 正常复测与原归档 239 条预测不同，净增 6 题，保留原成绩。输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/value_audit_seed44_epoch5/`。

用户运行 `bash run_pathvqa_value_audit.sh`，提交 e592cfdb2e366633403be3d6ea411f5305554c2b，10:54:28 +08:00 起，stage=completed，exit_code=0。四份冻结权重各 6259 题、832 图、25149 个同图异问对。干预位置为各层 value_norms 前，依次 z、g、z−g、2z−g，g 为同图最终 merger Value 空间均值，原生通路和门控保留。贪心 raw，32 tokens。核验 binding.json 权重、配置和归档 SHA256，逐题核对元数据与规范化判分。输出下各模型目录为 summary.json 和按 image_id 保存的逐题、逐对记录。各子集内按图像聚类配对重采样 10000 次 default_rng(42)，按题计权，百分位 95% CI，固定权重，分组探索性未作多重校正。rest 排除 What is present? 和 Where is this? 两个模板。

V1 历史 3755/6259，本次 3761/6259，239 条不一致涉及 166 图，其中 what 190 条、yes/no 21、how 14、where 9、when 3、why 2；27 改对、21 改错。来源未确定。仅看预测一致的 6020 题，四种模式正确数 3734、3648、3481、3683。其他三模型均零差异。

### value_audit_seed44_epoch5/v1

检查点 `pathvqa/outputs/阶段一/pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629/checkpoints/epoch_5`，权重 SHA256 fe204f9a0db709a0aa4f8c423f97ee0001b7f4ef6a160e5e01a1ab6ff1bea93c。归档 comparisons SHA256 128ad1b987ddb5f76a12e657d5b4099a428af070ceffec6b70f499e037de53e5。

|准确率 %|正常|纯全局|纯增量|两倍增量|
|---|---:|---:|---:|---:|
|overall|60.0895|58.7154|55.9355|59.1948|
|what|23.6264|21.6248|18.4066|21.8603|
|free-form|29.3235|26.8347|21.5699|27.6962|
|other|7.1429|7.1429|7.1429|7.1429|
|yes/no|90.944|90.688|90.4|90.784|
|how|8.5271|8.5271|7.7519|8.5271|
|where|74.5721|67.7262|47.9218|73.1051|
|why|0|4.7619|0|0|
|when|0|0|0|0|

|分组|样本|纯全局 改对/错 Δpp [CI]|纯增量|两倍增量|
|---|---:|---|---|---|
|all|6259|85/171 -1.374 [-1.95,-0.799]|129/389 -4.154 [-4.9803,-3.3275]|49/105 -0.8947 [-1.3072,-0.4959]|
|yn|3125|27/35 -0.256 [-0.7407,0.2241]|51/68 -0.544 [-1.245,0.1598]|20/25 -0.16 [-0.5722,0.2572]|
|ff|3134|58/136 -2.4888 [-3.5404,-1.4594]|78/321 -7.7537 [-9.2206,-6.2997]|29/80 -1.6273 [-2.3325,-0.9521]|
|what|2548|47/98 -2.0016 [-3.0986,-0.8906]|65/198 -5.2198 [-6.6641,-3.7675]|18/63 -1.7661 [-2.5437,-1.0326]|
|where|409|9/37 -6.846 [-10.1948,-3.6765]|13/122 -26.6504 [-31.5403,-21.7604]|11/17 -1.467 [-3.9216,0.9804]|
|rest|4696|43/63 -0.4259 [-0.8378,0]|75/167 -1.9591 [-2.6034,-1.3001]|30/41 -0.2342 [-0.592,0.1258]|

诊断中位数。pairs 每项为对数及原始 5/11/17、中心化 5/11/17 余弦，ww 为 what 与 where 配对，im 为先图内中位再按图取中位。换问相对差为同层增量差范数除以全局范数，使用同图 rho 和余弦按余弦定理还原。门控变化为两组三维权重的总变差距离。

```json
{
 "medians": {
  "normal_norm": 77.470383,
  "global_value_norm": 21.680145,
  "rho5": 0.256466,
  "gate5": 0.30249,
  "rho11": 0.176974,
  "gate11": 0.12404,
  "rho17": 0.372779,
  "gate17": 0.210253,
  "raw_5_11": 0.966778,
  "centered_5_11": 0.558466,
  "raw_5_17": 0.958609,
  "centered_5_17": 0.675645,
  "raw_11_17": 0.963339,
  "centered_11_17": 0.707051,
  "global_norm": 74.900032,
  "global_shift_cos": 0.992034,
  "global_shift_delta": 0.189033,
  "residual_norm": 54.630043,
  "residual_shift_cos": 0.957034,
  "residual_shift_delta": 0.456926,
  "double_norm": 75.913857,
  "double_shift_cos": 0.99776,
  "double_shift_delta": 0.109533
 },
 "pairs": {
  "all": [
   25149,
   [0.99556,0.99624,0.99451,0.9154,0.97316,0.95586]
  ],
  "cross": [
   16572,
   [0.99652,0.9975,0.99562,0.92215,0.97885,0.96932]
  ],
  "yes/no": [
   5889,
   [0.99681,0.99638,0.99531,0.94014,0.98362,0.96024]
  ],
  "what": [
   2641,
   [0.97156,0.9691,0.97207,0.64997,0.86567,0.66945]
  ],
  "ww": [
   1259,
   [0.98323,0.98285,0.98202,0.75698,0.90986,0.83887]
  ]
 },
 "im": [
  827,
  [0.99219,0.99218,0.99175,0.89586,0.95023,0.91101]
 ],
 "relative_diff_p50_p90": [
  [0.0997,0.1004,0.1233],
  [0.3731,0.3781,0.7295]
 ],
 "gate_tv_p50_p90": [0.3859,0.9412]
}
```

### value_audit_seed44_epoch5/c1

检查点 `pathvqa/outputs/阶段一/C1/pathvqa_v1_c1_cosine_qk_answer90_stop10_lr3e4_5ep_seed44_20261217_100333_1415/checkpoints/epoch_5`，权重 SHA256 9cc02f9104534b7f0cdab85675fde2dc5f018230559cd75b98ce3ce690b23c93。归档 comparisons SHA256 d83d3628fa7b3a1eeae9eae0b5c0000e52c335f0cffc36ed3db5605b2d394fc6。

|准确率 %|正常|纯全局|纯增量|两倍增量|
|---|---:|---:|---:|---:|
|overall|59.6261|56.6225|55.9674|58.8113|
|what|21.3893|18.6421|17.1507|20.1334|
|free-form|27.1538|22.9419|21.4103|25.8456|
|other|7.1429|7.1429|7.1429|7.1429|
|yes/no|92.192|90.4|90.624|91.872|
|how|10.0775|7.7519|9.3023|10.0775|
|where|71.1491|56.7237|54.0342|68.9487|
|why|4.7619|4.7619|0|4.7619|
|when|0|0|0|0|

|分组|样本|纯全局 改对/错 Δpp [CI]|纯增量|两倍增量|
|---|---:|---|---|---|
|all|6259|180/368 -3.0037 [-3.8412,-2.1875]|114/343 -3.6587 [-4.422,-2.9231]|62/113 -0.8148 [-1.2779,-0.3603]|
|yn|3125|66/122 -1.792 [-2.5902,-1.0017]|42/91 -1.568 [-2.3161,-0.8217]|12/22 -0.32 [-0.6882,0.0324]|
|ff|3134|114/246 -4.2119 [-5.6598,-2.7967]|72/252 -5.7435 [-7.0243,-4.4757]|50/91 -1.3082 [-2.1147,-0.5131]|
|what|2548|95/165 -2.7473 [-4.1535,-1.3475]|63/171 -4.2386 [-5.5842,-2.988]|41/73 -1.2559 [-2.1569,-0.4005]|
|where|409|17/76 -14.4254 [-18.8725,-10.049]|9/79 -17.1149 [-21.4634,-12.9584]|9/18 -2.2005 [-4.6569,0.2451]|
|rest|4696|89/183 -2.0017 [-2.6792,-1.3279]|50/170 -2.5554 [-3.1965,-1.9317]|15/38 -0.4898 [-0.816,-0.1744]|

诊断中位数。pairs 每项为对数及原始 5/11/17、中心化 5/11/17 余弦，ww 为 what 与 where 配对，im 为先图内中位再按图取中位。换问相对差为同层增量差范数除以全局范数，使用同图 rho 和余弦按余弦定理还原。门控变化为两组三维权重的总变差距离。

```json
{
 "medians": {
  "normal_norm": 65.143074,
  "global_value_norm": 21.61524,
  "rho5": 0.500307,
  "gate5": 0.282788,
  "rho11": 0.665571,
  "gate11": 0.390956,
  "rho17": 0.463993,
  "gate17": 0.330668,
  "raw_5_11": 0.757879,
  "centered_5_11": -0.102651,
  "raw_5_17": 0.772397,
  "centered_5_17": -0.057984,
  "raw_11_17": 0.808919,
  "centered_11_17": -0.039553,
  "global_norm": 62.049824,
  "global_shift_cos": 0.945372,
  "global_shift_delta": 0.355129,
  "residual_norm": 48.276096,
  "residual_shift_cos": 0.942844,
  "residual_shift_delta": 0.415328,
  "double_norm": 64.864441,
  "double_shift_cos": 0.994746,
  "double_shift_delta": 0.123612
 },
 "pairs": {
  "all": [
   25149,
   [0.99726,0.99632,0.99696,0.99016,0.98696,0.98545]
  ],
  "cross": [
   16572,
   [0.99573,0.995,0.99503,0.9836,0.98249,0.97484]
  ],
  "yes/no": [
   5889,
   [0.99946,0.99898,0.99938,0.99788,0.99656,0.99716]
  ],
  "what": [
   2641,
   [0.99641,0.99316,0.99262,0.98789,0.97599,0.96595]
  ],
  "ww": [
   1259,
   [0.98974,0.99248,0.98551,0.95663,0.97484,0.93134]
  ]
 },
 "im": [
  827,
  [0.9965,0.99603,0.99668,0.98603,0.98504,0.9829]
 ],
 "relative_diff_p50_p90": [
  [0.0955,0.1305,0.0918],
  [0.2727,0.3911,0.2916]
 ],
 "gate_tv_p50_p90": [0.0426,0.1244]
}
```

### value_audit_seed44_epoch5/d1

检查点 `pathvqa/outputs/阶段一/D/20261217_162406_11245/d1/checkpoints/epoch_5`，权重 SHA256 30669f00cc593d669e080c286d712d47eac1f35803dcced89d56ce89f0d1209b。归档 comparisons SHA256 43c377967c8bdec31ec146995ae4af9e4a9e550d4ab0125e5a13a30ac8365972。

|准确率 %|正常|纯全局|纯增量|两倍增量|
|---|---:|---:|---:|---:|
|overall|59.8019|58.7314|55.8556|59.1788|
|what|22.4097|21.1146|16.3265|21.2323|
|free-form|28.0472|26.5156|21.0593|26.8028|
|other|7.1429|7.1429|7.1429|7.1429|
|yes/no|91.648|91.04|90.752|91.648|
|how|10.0775|8.5271|10.0775|10.0775|
|where|71.8826|68.7042|56.2347|69.6822|
|why|0|0|0|0|
|when|0|0|0|0|

|分组|样本|纯全局 改对/错 Δpp [CI]|纯增量|两倍增量|
|---|---:|---|---|---|
|all|6259|92/159 -1.0705 [-1.6722,-0.4931]|119/366 -3.9463 [-4.7414,-3.161]|59/98 -0.6231 [-1.0727,-0.1742]|
|yn|3125|24/43 -0.608 [-1.1182,-0.0972]|46/74 -0.896 [-1.6145,-0.1924]|16/16 0 [-0.3871,0.3611]|
|ff|3134|68/116 -1.5316 [-2.5333,-0.5289]|73/292 -6.9879 [-8.3611,-5.6364]|43/82 -1.2444 [-2.0271,-0.4551]|
|what|2548|53/86 -1.2951 [-2.4012,-0.2364]|60/215 -6.0832 [-7.5403,-4.6948]|33/63 -1.1774 [-2.0529,-0.3269]|
|where|409|15/28 -3.1785 [-6.357,0]|13/77 -15.6479 [-20.0489,-11.2469]|10/19 -2.2005 [-4.8783,0.2451]|
|rest|4696|35/73 -0.8092 [-1.246,-0.3679]|63/159 -2.0443 [-2.6761,-1.4276]|26/42 -0.3407 [-0.692,0]|

诊断中位数。pairs 每项为对数及原始 5/11/17、中心化 5/11/17 余弦，ww 为 what 与 where 配对，im 为先图内中位再按图取中位。换问相对差为同层增量差范数除以全局范数，使用同图 rho 和余弦按余弦定理还原。门控变化为两组三维权重的总变差距离。

```json
{
 "medians": {
  "normal_norm": 73.289185,
  "global_value_norm": 21.68577,
  "rho5": 0.433802,
  "gate5": 0.211177,
  "rho11": 0.323001,
  "gate11": 0.107086,
  "rho17": 0.443465,
  "gate17": 0.492538,
  "raw_5_11": 0.934733,
  "centered_5_11": 0.41843,
  "raw_5_17": 0.887741,
  "centered_5_17": 0.2375,
  "raw_11_17": 0.945847,
  "centered_11_17": 0.505916,
  "global_norm": 67.384827,
  "global_shift_cos": 0.984401,
  "global_shift_delta": 0.206176,
  "residual_norm": 70.48391,
  "residual_shift_cos": 0.917973,
  "residual_shift_delta": 0.470479,
  "double_norm": 76.326035,
  "double_shift_cos": 0.995164,
  "double_shift_delta": 0.12138
 },
 "pairs": {
  "all": [
   25149,
   [0.99932,0.99966,0.99932,0.99732,0.99862,0.99742]
  ],
  "cross": [
   16572,
   [0.99953,0.99977,0.99951,0.99797,0.99895,0.9982]
  ],
  "yes/no": [
   5889,
   [0.99988,0.99993,0.99985,0.99963,0.99971,0.99962]
  ],
  "what": [
   2641,
   [0.99161,0.9953,0.99061,0.97849,0.97715,0.97777]
  ],
  "ww": [
   1259,
   [0.99294,0.9959,0.99143,0.98236,0.98377,0.98113]
  ]
 },
 "im": [
  827,
  [0.99656,0.99771,0.99621,0.99054,0.99266,0.98963]
 ],
 "relative_diff_p50_p90": [
  [0.043,0.031,0.0467],
  [0.3257,0.2171,0.3781]
 ],
 "gate_tv_p50_p90": [0.1336,0.8991]
}
```

### value_audit_seed44_epoch5/d2

检查点 `pathvqa/outputs/阶段一/D/20261217_162406_11245/d2/checkpoints/epoch_5`，权重 SHA256 b336f060632ce6c768edc79962f4edd273f943b71d7912b21d843ebf7465e53c。归档 comparisons SHA256 2732eddb2a1836265b8129d5ed877ebab9c1d4d484849d38eca711e4873a768c。

|准确率 %|正常|纯全局|纯增量|两倍增量|
|---|---:|---:|---:|---:|
|overall|59.5622|58.6356|55.584|58.8273|
|what|22.292|22.0565|16.248|20.9576|
|free-form|27.0581|26.1966|20.0064|25.9094|
|other|7.1429|7.1429|7.1429|7.1429|
|yes/no|92.16|91.168|91.264|91.84|
|how|10.0775|11.6279|10.0775|10.8527|
|where|64.7922|59.4132|48.6553|64.0587|
|why|4.7619|0|0|4.7619|
|when|0|0|0|0|

|分组|样本|纯全局 改对/错 Δpp [CI]|纯增量|两倍增量|
|---|---:|---|---|---|
|all|6259|128/186 -0.9267 [-1.562,-0.2745]|124/373 -3.9783 [-4.7564,-3.2273]|71/117 -0.7349 [-1.1867,-0.2892]|
|yn|3125|33/64 -0.992 [-1.6119,-0.4115]|45/73 -0.896 [-1.5684,-0.2524]|21/31 -0.32 [-0.7808,0.1295]|
|ff|3134|95/122 -0.8615 [-1.9539,0.2511]|79/300 -7.0517 [-8.4696,-5.6862]|50/86 -1.1487 [-1.9752,-0.351]|
|what|2548|80/86 -0.2355 [-1.417,0.9427]|70/224 -6.044 [-7.5332,-4.5868]|35/69 -1.3344 [-2.1974,-0.5064]|
|where|409|13/35 -5.379 [-8.781,-2.1951]|8/74 -16.1369 [-20.2934,-12.0098]|13/16 -0.7335 [-3.4146,1.7157]|
|rest|4696|58/86 -0.5963 [-1.1205,-0.0851]|67/164 -2.0656 [-2.7016,-1.4343]|39/49 -0.2129 [-0.6033,0.1885]|

诊断中位数。pairs 每项为对数及原始 5/11/17、中心化 5/11/17 余弦，ww 为 what 与 where 配对，im 为先图内中位再按图取中位。换问相对差为同层增量差范数除以全局范数，使用同图 rho 和余弦按余弦定理还原。门控变化为两组三维权重的总变差距离。

```json
{
 "medians": {
  "normal_norm": 59.365059,
  "global_value_norm": 21.561104,
  "rho5": 0.385826,
  "gate5": 0.203816,
  "rho11": 0.344555,
  "gate11": 0.156902,
  "rho17": 0.439005,
  "gate17": 0.62884,
  "raw_5_11": 0.924274,
  "centered_5_11": 0.247715,
  "raw_5_17": 0.890806,
  "centered_5_17": 0.306365,
  "raw_11_17": 0.912585,
  "centered_11_17": 0.163249,
  "global_norm": 61.891327,
  "global_shift_cos": 0.979109,
  "global_shift_delta": 0.256275,
  "residual_norm": 29.741016,
  "residual_shift_cos": 0.887323,
  "residual_shift_delta": 0.594015,
  "double_norm": 54.624992,
  "double_shift_cos": 0.993662,
  "double_shift_delta": 0.146873
 },
 "pairs": {
  "all": [
   25149,
   [0.99888,0.99958,0.99889,0.99345,0.99734,0.99285]
  ],
  "cross": [
   16572,
   [0.99923,0.99971,0.99925,0.99551,0.99813,0.99541]
  ],
  "yes/no": [
   5889,
   [0.99903,0.99954,0.99962,0.99718,0.99861,0.99833]
  ],
  "what": [
   2641,
   [0.95364,0.97343,0.97109,0.81856,0.9183,0.91754]
  ],
  "ww": [
   1259,
   [0.97703,0.98279,0.98082,0.89596,0.94247,0.94721]
  ]
 },
 "im": [
  827,
  [0.9871,0.991,0.98901,0.946,0.97509,0.96546]
 ],
 "relative_diff_p50_p90": [
  [0.0625,0.0385,0.0599],
  [0.6212,0.4583,0.5947]
 ],
 "gate_tv_p50_p90": [0.1252,0.7998]
}
```

## 2026-12-18 PathVQA F1/F2 同图换问快筛完成

`question_audit_v1_seed44_epoch5_96`，阶段一 V1 seed44/data42 epoch5，短答 Validation 96 图 673 题。正常 60.6241%，只换 Query 59.7325%，只换 Gate 50.8172%，两者 49.9257%。Gate 相对 Query 低 8.9153 pp，配对图像聚类 95% CI [−11.740,−6.309]。三层合并后地图 TV 中位数 0.152/0.133/0.142。地图随问题变化，门控对本次换问更敏感，空间定位质量及重训练收益待验证。

用户运行 bash run_pathvqa_question_audit.sh，exit_code=0，提交 b7309f886a797dc2e91c77ff8f8b495122e71623。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/question_audit_v1_seed44_epoch5_96，summary.json、binding.json 和逐图记录。核对三项 SHA256、配对题目和判分。冻结 answer90/stop10，raw 贪心最多32 tokens。随机种子42抽取有不同问题的图，保留全部题，每题随机配同图异问，主模型文本不变，交换三路 Query、层门控或同时交换。按题计权，按图像配对 bootstrap 5000 次 seed42，固定权重和配对，子组探索未校正。正常与归档有21条规范化预测差异，采用当次正常作对照。下列附加统计顺序为题数、正常/Query/Gate/两者正确数、Gate减Query/Query减正常/Gate减正常的95%区间(pp)。stable 为剔除归档差异，q_y 和 q_w 为同题型 yes/no 和 what，gate_by_type 为5/11/17平均权重。

```json
{
 "yes/no": [
  333,
  [
   301,
   300,
   287,
   285
  ],
  [
   -6.515,
   -1.441
  ],
  [
   -1.294,
   0.635
  ],
  [
   -6.991,
   -1.582
  ]
 ],
 "what": [
  273,
  [
   66,
   64,
   34,
   31
  ],
  [
   -15.731,
   -6.69
  ],
  [
   -3.766,
   1.987
  ],
  [
   -17.037,
   -6.849
  ]
 ],
 "where": [
  52,
  [
   40,
   38,
   20,
   19
  ],
  [
   -48.077,
   -21.154
  ],
  [
   -9.615,
   0
  ],
  [
   -51.923,
   -25
  ]
 ],
 "all": [
  673,
  [
   408,
   402,
   342,
   336
  ],
  [
   -11.74,
   -6.309
  ],
  [
   -2.378,
   0.536
  ],
  [
   -12.972,
   -6.825
  ]
 ],
 "stable": [
  652,
  [
   408,
   401,
   341,
   335
  ],
  [
   -12.041,
   -6.614
  ],
  [
   -2.585,
   0.314
  ],
  [
   -13.456,
   -7.267
  ]
 ],
 "gate_by_type": {
  "yes/no": [
   0.1909,
   0.5062,
   0.3029
  ],
  "what": [
   0.2591,
   0.5759,
   0.165
  ],
  "where": [
   0.7263,
   0.0993,
   0.1744
  ]
 },
 "q_y": [
  145,
  [
   134,
   134,
   128,
   127
  ],
  [
   -8.148,
   -0.676
  ],
  [
   -2.098,
   2.027
  ],
  [
   -8.088,
   -0.676
  ]
 ],
 "q_w": [
  79,
  [
   12,
   13,
   3,
   1
  ],
  [
   -21.431,
   -5.882
  ],
  [
   -5.263,
   7.692
  ],
  [
   -22.078,
   -2.151
  ]
 ]
}
```

逐条件指标及同题型和跨题型分组，accuracy 单位为%，delta_pp 和 ci95 单位为百分点。

```json
{
 "overall": {
  "n": 673,
  "images": 96,
  "medians": {
   "gate_tv": 0.31896907091140747,
   "u_cos": 0.8700269272306506,
   "u_rel": 0.6232756972312927,
   "shift_cos": 0.9699051575549569,
   "shift_rel": 0.28023651242256165,
   "q5_cos": 0.9352499926849023,
   "q5_rel": 0.4319436252117157,
   "logits5_cos": 0.8966005226340107,
   "logits5_rel": 0.6264875531196594,
   "z5_cos": 0.9972433368002241,
   "z5_rel": 0.08497784286737442,
   "q11_cos": 0.8463070549923735,
   "q11_rel": 0.5917019248008728,
   "logits11_cos": 0.9669486994212149,
   "logits11_rel": 0.3771495223045349,
   "z11_cos": 0.9984121997052819,
   "z11_rel": 0.06409499049186707,
   "q17_cos": 0.9580292023647589,
   "q17_rel": 0.40040162205696106,
   "logits17_cos": 0.9728632979565387,
   "logits17_rel": 0.2683354914188385,
   "z17_cos": 0.9976130289084623,
   "z17_rel": 0.07715726643800735,
   "patch5_js_bits": 0.03523445129394531,
   "patch5_tv": 0.17620748281478882,
   "patch5_top_overlap": 0.6625,
   "map5_js_bits": 0.02535104751586914,
   "map5_tv": 0.1516445130109787,
   "map5_top_overlap": 0.675,
   "map5_center": 0.03600117564201355,
   "patch11_js_bits": 0.022849082946777344,
   "patch11_tv": 0.14570926129817963,
   "patch11_top_overlap": 0.8375,
   "map11_js_bits": 0.01900005340576172,
   "map11_tv": 0.1325700879096985,
   "map11_top_overlap": 0.8,
   "map11_center": 0.020959004759788513,
   "patch17_js_bits": 0.031813621520996094,
   "patch17_tv": 0.17013700306415558,
   "patch17_top_overlap": 0.8411764705882353,
   "map17_js_bits": 0.02246856689453125,
   "map17_tv": 0.14158937335014343,
   "map17_top_overlap": 0.825,
   "map17_center": 0.019076839089393616,
   "query_shift_delta": 0.037072233855724335,
   "gate_shift_delta": 0.2817423939704895,
   "both_shift_delta": 0.28023651242256165
  },
  "archive_mismatch": 21,
  "normal": {
   "accuracy": 60.62407132243685,
   "delta_pp": 0,
   "ci95": [
    0,
    0
   ],
   "gains": 0,
   "losses": 0,
   "changed": 0
  },
  "query": {
   "accuracy": 59.73254086181278,
   "delta_pp": -0.8915304606240713,
   "ci95": [
    -2.3777056277056277,
    0.5356937955905222
   ],
   "gains": 5,
   "losses": 11,
   "changed": 60
  },
  "gate": {
   "accuracy": 50.81723625557206,
   "delta_pp": -9.806835066864785,
   "ci95": [
    -12.972150339839123,
    -6.824830341150817
   ],
   "gains": 8,
   "losses": 74,
   "changed": 184
  },
  "both": {
   "accuracy": 49.925705794947994,
   "delta_pp": -10.698365527488855,
   "ci95": [
    -13.910554239630367,
    -7.716049382716049
   ],
   "gains": 7,
   "losses": 79,
   "changed": 193
  }
 },
 "same_type": {
  "n": 224,
  "images": 84,
  "medians": {
   "gate_tv": 0.781625509262085,
   "u_cos": 0.006381440598010896,
   "u_rel": 1.1135547161102295,
   "shift_cos": 0.3592671044278901,
   "shift_rel": 1.019173264503479,
   "q5_cos": 0.508219395764982,
   "q5_rel": 0.9213668704032898,
   "logits5_cos": 0.7973604990949628,
   "logits5_rel": 0.752264142036438,
   "z5_cos": 0.9939242716494284,
   "z5_rel": 0.11588570475578308,
   "q11_cos": 0.4499778924982299,
   "q11_rel": 0.9215834736824036,
   "logits11_cos": 0.9660807131125271,
   "logits11_rel": 0.7511046230792999,
   "z11_cos": 0.9930146782802262,
   "z11_rel": 0.12727473676204681,
   "q17_cos": 0.33637240356113757,
   "q17_rel": 1.1602394580841064,
   "logits17_cos": 0.8311151764878857,
   "logits17_rel": 0.5804623365402222,
   "z17_cos": 0.9932317368685841,
   "z17_rel": 0.12384101748466492,
   "patch5_js_bits": 0.15901756286621094,
   "patch5_tv": 0.3784850537776947,
   "patch5_top_overlap": 0.5724264705882354,
   "map5_js_bits": 0.1216733455657959,
   "map5_tv": 0.3300261050462723,
   "map5_top_overlap": 0.6148255813953488,
   "map5_center": 0.05460411310195923,
   "patch11_js_bits": 0.17153549194335938,
   "patch11_tv": 0.39986060559749603,
   "patch11_top_overlap": 0.8875,
   "map11_js_bits": 0.10818004608154297,
   "map11_tv": 0.31126950681209564,
   "map11_top_overlap": 0.725,
   "map11_center": 0.03198920376598835,
   "patch17_js_bits": 0.1432666778564453,
   "patch17_tv": 0.3643292188644409,
   "patch17_top_overlap": 0.6085633116883117,
   "map17_js_bits": 0.08517026901245117,
   "map17_tv": 0.2744266092777252,
   "map17_top_overlap": 0.55,
   "map17_center": 0.02848466206341982,
   "query_shift_delta": 0.05652956664562225,
   "gate_shift_delta": 1.0022942423820496,
   "both_shift_delta": 1.019173264503479
  },
  "archive_mismatch": 8,
  "normal": {
   "accuracy": 65.17857142857143,
   "delta_pp": 0,
   "ci95": [
    0,
    0
   ],
   "gains": 0,
   "losses": 0,
   "changed": 0
  },
  "query": {
   "accuracy": 65.625,
   "delta_pp": 0.4464285714285714,
   "ci95": [
    -1.9607843137254901,
    3.0973451327433628
   ],
   "gains": 4,
   "losses": 3,
   "changed": 30
  },
  "gate": {
   "accuracy": 58.48214285714286,
   "delta_pp": -6.696428571428571,
   "ci95": [
    -11.230447860962567,
    -2.597234371845773
   ],
   "gains": 3,
   "losses": 18,
   "changed": 63
  },
  "both": {
   "accuracy": 57.14285714285714,
   "delta_pp": -8.035714285714286,
   "ci95": [
    -12.442495203813216,
    -4.225203541926668
   ],
   "gains": 1,
   "losses": 19,
   "changed": 65
  }
 },
 "cross_type": {
  "n": 449,
  "images": 92,
  "medians": {
   "gate_tv": 0.2904856503009796,
   "u_cos": 0.8700269272306506,
   "u_rel": 0.5963882207870483,
   "shift_cos": 0.9730056147061051,
   "shift_rel": 0.24252280592918396,
   "q5_cos": 0.951873800480416,
   "q5_rel": 0.4078603982925415,
   "logits5_cos": 0.9158315558557001,
   "logits5_rel": 0.4427609443664551,
   "z5_cos": 0.9974591329823259,
   "z5_rel": 0.07952221482992172,
   "q11_cos": 0.8463070549923735,
   "q11_rel": 0.5787625312805176,
   "logits11_cos": 0.9692772392969902,
   "logits11_rel": 0.3701770305633545,
   "z11_cos": 0.9987763492551593,
   "z11_rel": 0.053243957459926605,
   "q17_cos": 0.9584690468267022,
   "q17_rel": 0.3796735405921936,
   "logits17_cos": 0.9758272563190786,
   "logits17_rel": 0.25293901562690735,
   "z17_cos": 0.9979333431295669,
   "z17_rel": 0.07167340815067291,
   "patch5_js_bits": 0.031183242797851562,
   "patch5_tv": 0.16718563437461853,
   "patch5_top_overlap": 0.69375,
   "map5_js_bits": 0.02274036407470703,
   "map5_tv": 0.14171110093593597,
   "map5_top_overlap": 0.725,
   "map5_center": 0.03418230265378952,
   "patch11_js_bits": 0.01735973358154297,
   "patch11_tv": 0.12528963387012482,
   "patch11_top_overlap": 0.8375,
   "map11_js_bits": 0.01351308822631836,
   "map11_tv": 0.11308877170085907,
   "map11_top_overlap": 0.825,
   "map11_center": 0.017785539850592613,
   "patch17_js_bits": 0.028349876403808594,
   "patch17_tv": 0.16180412471294403,
   "patch17_top_overlap": 0.85,
   "map17_js_bits": 0.018375396728515625,
   "map17_tv": 0.13179922103881836,
   "map17_top_overlap": 0.8372093023255814,
   "map17_center": 0.017627203837037086,
   "query_shift_delta": 0.033488232642412186,
   "gate_shift_delta": 0.23833128809928894,
   "both_shift_delta": 0.24252280592918396
  },
  "archive_mismatch": 13,
  "normal": {
   "accuracy": 58.35189309576837,
   "delta_pp": 0,
   "ci95": [
    0,
    0
   ],
   "gains": 0,
   "losses": 0,
   "changed": 0
  },
  "query": {
   "accuracy": 56.792873051224944,
   "delta_pp": -1.55902004454343,
   "ci95": [
    -3.0770142180094786,
    -0.22984569359156096
   ],
   "gains": 1,
   "losses": 8,
   "changed": 30
  },
  "gate": {
   "accuracy": 46.99331848552338,
   "delta_pp": -11.358574610244988,
   "ci95": [
    -14.862346686318892,
    -8.037772289766972
   ],
   "gains": 5,
   "losses": 56,
   "changed": 121
  },
  "both": {
   "accuracy": 46.32516703786192,
   "delta_pp": -12.026726057906458,
   "ci95": [
    -15.531966535839702,
    -8.571428571428571
   ],
   "gains": 6,
   "losses": 60,
   "changed": 128
  }
 }
}
```

## 2026-12-18 PathVQA 四种 Value 冻结诊断完成

`value_sources_v1_seed44_epoch5_96`，阶段一 V1 seed44/data42 epoch5，Validation 96 图 673 对。按空间 RMS 向量长度校正后，同图换问摘要差相对 final 的逐图配对中位比，5/11/17 层 DeepStack 为 0.7729/0.7644/0.9266，原始 Patch 为 1.4960/0.5494/0.8028。第 5 层 Patch 在 88/96 图超过 final，值得优先验证单层替换。去均值保持差向量。仅测表征，无生成、准确率或训练收益结论。

用户执行 bash run_pathvqa_value_sources.sh，exit_code=0，提交 3ec0a57bf47c46eb5f42fc0416fd2c86f5b15abd。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/value_sources_v1_seed44_epoch5_96，binding.json、summary.json、96 份逐图记录。校验权重、配置、归档、F1 binding 与全部地图文件 SHA256、问题和 donor ID，并由逐图文件复算全部汇总一致。固定 F1 输入、Visual18 和换问地图，每图首题校验合并地图。final/DeepStack 使用 2×2 聚合权重，Patch 和去均值 Patch 使用细粒度权重。不同空间分辨率和来源同时变化。

geometry 按图、pairs 按题取中位数。参与率秩基于空间中心化协方差，位置余弦为各异位置对平均。relative 为差范数除以原摘要范数，spatial_fraction 为差范数除以各位置去均值向量的 RMS 长度，gain 为差范数除以同 L2 范数各向同性零和权重差下的预期 RMS。within_cell_relative 为格内均分前后换问差向量的改变量范数除以原差范数，可大于1。
```json
{
 "5": {
  "final": {
   "image_medians": {
    "positions": 400,
    "width": 2560,
    "spatial_rms": 0.5438245832920074,
    "participation_rank": 13.575663089752197,
    "mean_pair_cos": 0.46831198036670685
   },
   "pair_medians": {
    "cos": 0.9972435235977173,
    "delta_l2": 1.7980027198791504,
    "relative": 0.08497785776853561,
    "spatial_fraction": 0.06542813777923584,
    "gain": 1.6615651845932007
   }
  },
  "deepstack": {
   "image_medians": {
    "positions": 400,
    "width": 2560,
    "spatial_rms": 0.2540656328201294,
    "participation_rank": 16.966014862060547,
    "mean_pair_cos": 0.3941892087459564
   },
   "pair_medians": {
    "cos": 0.9915027022361755,
    "delta_l2": 0.6605326533317566,
    "relative": 0.14163362979888916,
    "spatial_fraction": 0.052233245223760605,
    "gain": 1.3865818977355957
   }
  },
  "patch": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.3164941966533661,
    "participation_rank": 23.938493728637695,
    "mean_pair_cos": 0.42693884670734406
   },
   "pair_medians": {
    "cos": 0.9948911666870117,
    "delta_l2": 0.9940024614334106,
    "relative": 0.10465268045663834,
    "spatial_fraction": 0.09817319363355637,
    "gain": 3.066082239151001
   }
  },
  "centered_patch": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.3164941966533661,
    "participation_rank": 23.938493728637695,
    "mean_pair_cos": 0.000055738837545504794,
    "delta_error": 0.0000016274518657155568
   },
   "pair_medians": {
    "cos": 0.9115394353866577,
    "delta_l2": 0.994002640247345,
    "relative": 0.5318148732185364,
    "spatial_fraction": 0.09817319363355637,
    "gain": 3.066082239151001,
    "within_cell_relative": 0.40422749519348145
   }
  }
 },
 "11": {
  "final": {
   "image_medians": {
    "positions": 400,
    "width": 2560,
    "spatial_rms": 0.5438245832920074,
    "participation_rank": 13.575663089752197,
    "mean_pair_cos": 0.46831198036670685
   },
   "pair_medians": {
    "cos": 0.9984122514724731,
    "delta_l2": 1.552448034286499,
    "relative": 0.06409502774477005,
    "spatial_fraction": 0.05413166061043739,
    "gain": 1.8871487379074097
   }
  },
  "deepstack": {
   "image_medians": {
    "positions": 400,
    "width": 2560,
    "spatial_rms": 0.30722829699516296,
    "participation_rank": 16.590473175048828,
    "mean_pair_cos": 0.15506813675165176
   },
   "pair_medians": {
    "cos": 0.9955235123634338,
    "delta_l2": 0.6269415020942688,
    "relative": 0.10668690502643585,
    "spatial_fraction": 0.03924061357975006,
    "gain": 1.3542084693908691
   }
  },
  "patch": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 1.0659423470497131,
    "participation_rank": 1.2401027083396912,
    "mean_pair_cos": 0.4125565439462662
   },
   "pair_medians": {
    "cos": 0.995319664478302,
    "delta_l2": 0.9560887813568115,
    "relative": 0.1024724617600441,
    "spatial_fraction": 0.028077591210603714,
    "gain": 1.3702884912490845
   }
  },
  "centered_patch": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 1.0659423470497131,
    "participation_rank": 1.2401027083396912,
    "mean_pair_cos": 0.10824782028794289,
    "delta_error": 0.0000016664243389641342
   },
   "pair_medians": {
    "cos": 0.9763567447662354,
    "delta_l2": 0.9560889601707458,
    "relative": 0.3564590811729431,
    "spatial_fraction": 0.028077594935894012,
    "gain": 1.3702881336212158,
    "within_cell_relative": 0.6027031540870667
   }
  }
 },
 "17": {
  "final": {
   "image_medians": {
    "positions": 400,
    "width": 2560,
    "spatial_rms": 0.5438245832920074,
    "participation_rank": 13.575663089752197,
    "mean_pair_cos": 0.46831198036670685
   },
   "pair_medians": {
    "cos": 0.9976130127906799,
    "delta_l2": 1.8075284957885742,
    "relative": 0.07715725898742676,
    "spatial_fraction": 0.06747160851955414,
    "gain": 2.3521010875701904
   }
  },
  "deepstack": {
   "image_medians": {
    "positions": 400,
    "width": 2560,
    "spatial_rms": 0.2854042500257492,
    "participation_rank": 17.439851760864258,
    "mean_pair_cos": 0.3530929833650589
   },
   "pair_medians": {
    "cos": 0.9972174167633057,
    "delta_l2": 0.889983057975769,
    "relative": 0.0846099779009819,
    "spatial_fraction": 0.06370434910058975,
    "gain": 2.1774368286132812
   }
  },
  "patch": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 1.4074572920799255,
    "participation_rank": 1.8573796153068542,
    "mean_pair_cos": 0.488053560256958
   },
   "pair_medians": {
    "cos": 0.9958962798118591,
    "delta_l2": 2.388946056365967,
    "relative": 0.09484133869409561,
    "spatial_fraction": 0.05149194225668907,
    "gain": 2.1894047260284424
   }
  },
  "centered_patch": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 1.4074572920799255,
    "participation_rank": 1.8573796153068542,
    "mean_pair_cos": 0.04790344834327698,
    "delta_error": 0.000004218659569232841
   },
   "pair_medians": {
    "cos": 0.9859377145767212,
    "delta_l2": 2.388946056365967,
    "relative": 0.19176119565963745,
    "spatial_fraction": 0.051491908729076385,
    "gain": 2.189405679702759,
    "within_cell_relative": 0.6299471259117126
   }
  }
 }
}
```

补充统计。逐题算候选/final 比值，再图内取中位数，最后图间取中位数。数组依次为估计、按图等权 bootstrap 10000 次 seed42 百分位95%下限和上限、大于1的图数。within 为格内均分指标本身。rank_q 为原始 Patch 各图参与率秩 P10/P90，max_err 为中心化前后差向量最大误差。探索性分析，固定配对和权重，未多重校正。
```json
{
 "5": {
  "deepstack_spatial_fraction": [
   0.7729,
   0.6854,
   0.8516,
   28
  ],
  "deepstack_gain": [
   0.7729,
   0.6854,
   0.8516,
   28
  ],
  "deepstack_relative": [
   1.7595,
   1.6397,
   1.8995,
   89
  ],
  "patch_spatial_fraction": [
   1.496,
   1.4131,
   1.6198,
   88
  ],
  "patch_gain": [
   1.9302,
   1.7947,
   2.0763,
   91
  ],
  "patch_relative": [
   1.3291,
   1.2123,
   1.445,
   79
  ],
  "max_err": 0.0000044497865019366145,
  "rank_q": [
   7.281,
   55.154
  ],
  "within": [
   0.4423,
   0.3993,
   0.4846,
   0
  ]
 },
 "11": {
  "deepstack_spatial_fraction": [
   0.7644,
   0.7381,
   0.8028,
   11
  ],
  "deepstack_gain": [
   0.7644,
   0.7381,
   0.8028,
   11
  ],
  "deepstack_relative": [
   1.6194,
   1.5461,
   1.6753,
   96
  ],
  "patch_spatial_fraction": [
   0.5494,
   0.5294,
   0.6011,
   8
  ],
  "patch_gain": [
   0.6974,
   0.6649,
   0.75,
   15
  ],
  "patch_relative": [
   1.6457,
   1.493,
   1.7232,
   86
  ],
  "max_err": 0.0000027985277029074496,
  "rank_q": [
   1.194,
   1.303
  ],
  "within": [
   0.6113,
   0.5633,
   0.654,
   7
  ]
 },
 "17": {
  "deepstack_spatial_fraction": [
   0.9266,
   0.902,
   0.9664,
   27
  ],
  "deepstack_gain": [
   0.9266,
   0.902,
   0.9664,
   27
  ],
  "deepstack_relative": [
   1.0584,
   1.0179,
   1.0962,
   62
  ],
  "patch_spatial_fraction": [
   0.8028,
   0.7598,
   0.8441,
   13
  ],
  "patch_gain": [
   0.8994,
   0.8622,
   0.9449,
   30
  ],
  "patch_relative": [
   1.2295,
   1.1961,
   1.2756,
   83
  ],
  "max_err": 0.000008731255547900219,
  "rank_q": [
   1.742,
   2.121
  ],
  "within": [
   0.6086,
   0.5767,
   0.6354,
   1
  ]
 },
 "commit": "3ec0a57bf47c46eb5f42fc0416fd2c86f5b15abd"
}
```

## 2026-12-18 PathVQA Patch 归一化诊断完成

`patch_norm_v1_seed44_epoch5_96`，阶段一 V1 seed44/data42 epoch5，Validation 96 图 673 对。Layer 11/17 的峰值方差通道均为零基索引 62（各 96/96），高范数前 1% 位置重合率中位数 100%。逐 Patch LN 后参与率秩 1.24→29.01、1.86→19.45。按空间 RMS 校正的换问变化相对 raw 提升到 2.43、1.93 倍，按原摘要范数校正的变化接近持平。冻结表征诊断，未生成答案，准确率未测。

用户运行 bash run_pathvqa_patch_norm.sh，exit_code=0，提交 f650377637aabf81486c17c243f1221c4850a095，输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/patch_norm_v1_seed44_epoch5_96。SHA256 核验 V1 权重、配置、归档、F1 binding、96 份地图，核对全部问题及 donor ID，逐图复算汇总和跨图轴余弦。与上一轮 Value 对齐 ID 和 raw spatial_fraction。冻结 Visual18，每图一次视觉前向，CPU float64。逐位置无仿射 LN/RMSNorm eps=1e-6，L2 单位化，去 PC1 保留空间均值。参与率秩及主成分均基于空间中心化，几何按图、换问按题取中位数。rank_drop 为删除后重算的秩，随机删去等量位置用 seed42。top_norm 为按原始位置范数前 1% 向上取整；pc1_delta_fraction 为换问差向量在 PC1 上的能量占比。空间校正分母为去均值位置向量 RMS 长度，relative 分母为该问题自身摘要范数。
```json
{
 "5": {
  "raw": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.316494191,
    "participation_rank": 23.9384945,
    "mean_pair_cos": 0.426938853,
    "pc1_cumulative": 0.160897415,
    "pc2_cumulative": 0.225449805,
    "pc5_cumulative": 0.338848194,
    "pc10_cumulative": 0.437762576,
    "norm_max": 34.5539683,
    "norm_median": 13.2276368,
    "norm_max_over_median": 2.60991862,
    "top_norm_energy": 0.0394357146,
    "top_norm_pc1_share": 0.0195195379,
    "top_pc1_share": 0.0565919081,
    "peak_pc1_share": 0.0045909436,
    "pc1_mean_alignment": 0.349283346,
    "max_channel_share": 0.0281664621,
    "top10_channel_share": 0.138048333,
    "rank_drop_max": 23.7939708,
    "rank_drop_top1pct": 23.3198921,
    "rank_drop_random": 23.9003721,
    "rank_drop_peak_channel": 24.7672508,
    "rank_drop_top1pct_channels": 27.8214922
   },
   "pair_medians": {
    "cos": 0.994891154,
    "delta_l2": 0.994002705,
    "relative": 0.104652688,
    "spatial_fraction": 0.0981732059,
    "gain": 3.06608229,
    "top_norm_attention": 0.00462170807,
    "pc1_delta_fraction": 0.218383291
   },
   "cross_image_abs_pc1_cos_median": 0.59657669
  },
  "layernorm": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.816246615,
    "participation_rank": 43.0633319,
    "mean_pair_cos": 0.333213482,
    "pc1_cumulative": 0.0932139805,
    "pc2_cumulative": 0.157044258,
    "pc5_cumulative": 0.271312135,
    "pc10_cumulative": 0.380288406,
    "norm_max": 31.9999856,
    "norm_median": 31.999875,
    "norm_max_over_median": 1.00000345
   },
   "pair_medians": {
    "cos": 0.993189746,
    "delta_l2": 2.3465016,
    "relative": 0.119572019,
    "spatial_fraction": 0.0889794264,
    "gain": 3.04814831
   }
  },
  "l2": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.0236455181,
    "participation_rank": 26.5843143,
    "mean_pair_cos": 0.426938853,
    "pc1_cumulative": 0.157780003,
    "pc2_cumulative": 0.223881806,
    "pc5_cumulative": 0.32573155,
    "pc10_cumulative": 0.423582523,
    "norm_max": 1,
    "norm_median": 1,
    "norm_max_over_median": 1
   },
   "pair_medians": {
    "cos": 0.995038058,
    "delta_l2": 0.0721105629,
    "relative": 0.10245634,
    "spatial_fraction": 0.0964777503,
    "gain": 2.9941814
   }
  },
  "rmsnorm": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.756654369,
    "participation_rank": 26.5843079,
    "mean_pair_cos": 0.426938853,
    "pc1_cumulative": 0.157779964,
    "pc2_cumulative": 0.223881907,
    "pc5_cumulative": 0.325731567,
    "pc10_cumulative": 0.423582544,
    "norm_max": 31.9999863,
    "norm_median": 31.9999064,
    "norm_max_over_median": 1.00000246
   },
   "pair_medians": {
    "cos": 0.995038057,
    "delta_l2": 2.30753189,
    "relative": 0.102456343,
    "spatial_fraction": 0.096477813,
    "gain": 2.9941805
   }
  },
  "remove_pc1": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.288829457,
    "participation_rank": 59.1457642,
    "mean_pair_cos": 0.491826317,
    "pc1_cumulative": 0.0665095411,
    "pc2_cumulative": 0.118267778,
    "pc5_cumulative": 0.225387436,
    "pc10_cumulative": 0.338984123,
    "norm_max": 34.1103626,
    "norm_median": 12.5519704,
    "norm_max_over_median": 2.69911575
   },
   "pair_medians": {
    "cos": 0.996297186,
    "delta_l2": 0.772413317,
    "relative": 0.0888747459,
    "spatial_fraction": 0.0838831282,
    "gain": 2.89332099
   }
  }
 },
 "11": {
  "raw": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 1.06594242,
    "participation_rank": 1.24010292,
    "mean_pair_cos": 0.412556522,
    "pc1_cumulative": 0.897709041,
    "pc2_cumulative": 0.915876124,
    "pc5_cumulative": 0.934576597,
    "pc10_cumulative": 0.950154227,
    "norm_max": 360.908638,
    "norm_median": 14.2247666,
    "norm_max_over_median": 25.4826249,
    "top_norm_energy": 0.761159787,
    "top_norm_pc1_share": 0.845551328,
    "top_pc1_share": 0.845551328,
    "peak_pc1_share": 0.0788145238,
    "pc1_mean_alignment": 0.456984867,
    "max_channel_share": 0.716963782,
    "top10_channel_share": 0.8843347,
    "rank_drop_max": 1.26911154,
    "rank_drop_top1pct": 3.10021907,
    "rank_drop_random": 1.23759863,
    "rank_drop_peak_channel": 2.40797071,
    "rank_drop_top1pct_channels": 12.0793557
   },
   "pair_medians": {
    "cos": 0.995319596,
    "delta_l2": 0.956088766,
    "relative": 0.102472438,
    "spatial_fraction": 0.0280775887,
    "gain": 1.37028792,
    "top_norm_attention": 0.0064657639,
    "pc1_delta_fraction": 0.393684785
   },
   "cross_image_abs_pc1_cos_median": 0.999651278
  },
  "layernorm": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.833685254,
    "participation_rank": 29.0121562,
    "mean_pair_cos": 0.304528565,
    "pc1_cumulative": 0.112694844,
    "pc2_cumulative": 0.189290212,
    "pc5_cumulative": 0.345288391,
    "pc10_cumulative": 0.494113619,
    "norm_max": 31.9999999,
    "norm_median": 31.9998902,
    "norm_max_over_median": 1.00000343
   },
   "pair_medians": {
    "cos": 0.995362891,
    "delta_l2": 2.02928111,
    "relative": 0.103130939,
    "spatial_fraction": 0.0777924755,
    "gain": 3.08633719
   }
  },
  "l2": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.0239440049,
    "participation_rank": 23.4912519,
    "mean_pair_cos": 0.412556522,
    "pc1_cumulative": 0.135929972,
    "pc2_cumulative": 0.220477997,
    "pc5_cumulative": 0.377741394,
    "pc10_cumulative": 0.523576117,
    "norm_max": 1,
    "norm_median": 1,
    "norm_max_over_median": 1
   },
   "pair_medians": {
    "cos": 0.997051505,
    "delta_l2": 0.0560879377,
    "relative": 0.082042155,
    "spatial_fraction": 0.0724420944,
    "gain": 3.0338615
   }
  },
  "rmsnorm": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.766205974,
    "participation_rank": 23.4912464,
    "mean_pair_cos": 0.412556522,
    "pc1_cumulative": 0.135930044,
    "pc2_cumulative": 0.22047808,
    "pc5_cumulative": 0.377741456,
    "pc10_cumulative": 0.523576132,
    "norm_max": 31.9999999,
    "norm_median": 31.999919,
    "norm_max_over_median": 1.00000253
   },
   "pair_medians": {
    "cos": 0.997051506,
    "delta_l2": 1.79480949,
    "relative": 0.0820421731,
    "spatial_fraction": 0.0724420797,
    "gain": 3.0338601
   }
  },
  "remove_pc1": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.339079771,
    "participation_rank": 22.511214,
    "mean_pair_cos": 0.488903403,
    "pc1_cumulative": 0.151470344,
    "pc2_cumulative": 0.233544145,
    "pc5_cumulative": 0.382172096,
    "pc10_cumulative": 0.518219604,
    "norm_max": 22.674827,
    "norm_median": 14.8962119,
    "norm_max_over_median": 1.53660597
   },
   "pair_medians": {
    "cos": 0.997622697,
    "delta_l2": 0.782069992,
    "relative": 0.0714021762,
    "spatial_fraction": 0.0726655969,
    "gain": 3.04694239
   }
  }
 },
 "17": {
  "raw": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 1.40745729,
    "participation_rank": 1.85737983,
    "mean_pair_cos": 0.488053506,
    "pc1_cumulative": 0.730817451,
    "pc2_cumulative": 0.773098249,
    "pc5_cumulative": 0.838936876,
    "pc10_cumulative": 0.888794067,
    "norm_max": 410.51054,
    "norm_median": 31.8742537,
    "norm_max_over_median": 12.829921,
    "top_norm_energy": 0.567351219,
    "top_norm_pc1_share": 0.781785599,
    "top_pc1_share": 0.781785599,
    "peak_pc1_share": 0.0699899318,
    "pc1_mean_alignment": 0.395871698,
    "max_channel_share": 0.5707921,
    "top10_channel_share": 0.758329273,
    "rank_drop_max": 1.93783007,
    "rank_drop_top1pct": 6.39138056,
    "rank_drop_random": 1.84743027,
    "rank_drop_peak_channel": 5.62211632,
    "rank_drop_top1pct_channels": 19.9930747
   },
   "pair_medians": {
    "cos": 0.995896355,
    "delta_l2": 2.3889462,
    "relative": 0.0948413492,
    "spatial_fraction": 0.0514919068,
    "gain": 2.18940646,
    "top_norm_attention": 0.00116940556,
    "pc1_delta_fraction": 0.0252572576
   },
   "cross_image_abs_pc1_cos_median": 0.997200294
  },
  "layernorm": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.7322959,
    "participation_rank": 19.4471246,
    "mean_pair_cos": 0.463422426,
    "pc1_cumulative": 0.156226582,
    "pc2_cumulative": 0.250438971,
    "pc5_cumulative": 0.430924566,
    "pc10_cumulative": 0.581228719,
    "norm_max": 31.9999999,
    "norm_median": 31.9999825,
    "norm_max_over_median": 1.00000054
   },
   "pair_medians": {
    "cos": 0.995898384,
    "delta_l2": 2.25357194,
    "relative": 0.0935227148,
    "spatial_fraction": 0.0991533175,
    "gain": 4.0634893
   }
  },
  "l2": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.0223385179,
    "participation_rank": 19.0853712,
    "mean_pair_cos": 0.488053506,
    "pc1_cumulative": 0.154637646,
    "pc2_cumulative": 0.250400245,
    "pc5_cumulative": 0.438198376,
    "pc10_cumulative": 0.589670179,
    "norm_max": 1,
    "norm_median": 1,
    "norm_max_over_median": 1
   },
   "pair_medians": {
    "cos": 0.995866859,
    "delta_l2": 0.0696845749,
    "relative": 0.0912185752,
    "spatial_fraction": 0.101472882,
    "gain": 4.0213247
   }
  },
  "rmsnorm": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.714832193,
    "participation_rank": 19.0853706,
    "mean_pair_cos": 0.488053506,
    "pc1_cumulative": 0.15463765,
    "pc2_cumulative": 0.250400252,
    "pc5_cumulative": 0.438198398,
    "pc10_cumulative": 0.5896702,
    "norm_max": 31.9999999,
    "norm_median": 31.9999839,
    "norm_max_over_median": 1.0000005
   },
   "pair_medians": {
    "cos": 0.995866859,
    "delta_l2": 2.22990533,
    "relative": 0.0912185741,
    "spatial_fraction": 0.101472878,
    "gain": 4.0213245
   }
  },
  "remove_pc1": {
   "image_medians": {
    "positions": 1600,
    "width": 1024,
    "spatial_rms": 0.728244799,
    "participation_rank": 18.1297319,
    "mean_pair_cos": 0.537574963,
    "pc1_cumulative": 0.151901571,
    "pc2_cumulative": 0.254541071,
    "pc5_cumulative": 0.455718251,
    "pc10_cumulative": 0.613867064,
    "norm_max": 57.5445791,
    "norm_median": 32.8647376,
    "norm_max_over_median": 1.76205227
   },
   "pair_medians": {
    "cos": 0.9964661,
    "delta_l2": 2.35729242,
    "relative": 0.08696242,
    "spatial_fraction": 0.0971733349,
    "gain": 3.96973527
   }
  }
 }
}
```

补充配对分析。peak_channel、peak_patch 分别为最高方差通道、PC1 能量最高位置的常见索引与图数（零基）。layernorm/rmsnorm 后缀 final 或 raw 表示 spatial_fraction 相对上一轮最终 Merger 或当前原始 Patch 比值；ln_rel 为 LN 摘要相对变化中位数。第二组 relative、cos 为 LN/raw 同指标比值。比值按题配对，图内取中位后图间取中位；数组为估计、图像等权 bootstrap 10000 次 seed42 百分位 95% 下上限、比值大于1的图片数。固定样本和权重，多指标探索未校正。overlap 为 11/17 高范数前 1% 位置交集占比 P10/50/90，peak_same 为两层 PC1 能量峰位置相同图数，axes 为同图跨层 PC1 绝对余弦中位数，axis62 为两层 PC1 在通道 62 上的载荷平方中位数。
```json
{"5":{"peak_channel":[[618,69],[850,15],[407,11]],"peak_patch":[[965,2],[136,2],[1300,2]],"layernorm_final":[1.4514,1.3802,1.5621,88],"layernorm_raw":[0.991,0.9696,1.0119,41],"rmsnorm_final":[1.4415,1.3722,1.5439,87],"rmsnorm_raw":[0.9823,0.9668,0.9939,34],"ln_rel":0.11957201943262771},"11":{"peak_channel":[[62,96]],"peak_patch":[[69,5],[679,2],[1460,2]],"layernorm_final":[1.3153,1.2732,1.3869,88],"layernorm_raw":[2.4312,2.3003,2.4988,96],"rmsnorm_final":[1.2966,1.2594,1.3542,87],"rmsnorm_raw":[2.4037,2.2746,2.4851,96],"ln_rel":0.10313093865316109},"17":{"peak_channel":[[62,96]],"peak_patch":[[69,5],[679,2],[1460,2]],"layernorm_final":[1.5437,1.4369,1.6013,89],"layernorm_raw":[1.926,1.8804,1.9549,96],"rmsnorm_final":[1.5444,1.4436,1.6075,90],"rmsnorm_raw":[1.935,1.8862,1.9595,96],"ln_rel":0.09352271482056604},"commit":"f650377637aabf81486c17c243f1221c4850a095"}
{"5":{"relative":[1.2435,1.0843,1.3394,67],"cos":[0.9998,0.9983,1,28]},"11":{"relative":[0.9944,0.9536,1.0548,46],"cos":[1,1,1.0008,57]},"17":{"relative":[1.0041,0.9845,1.0262,51],"cos":[1,0.9999,1,38]},"commit":"f650377637aabf81486c17c243f1221c4850a095","overlap":[1,1,1],"peak_same":95,"axes":0.9946700915514373,"axis62":[0.7985873240542605,0.779211339120961]}
```

## 2026-12-19 PathVQA E0-A、E0-B、E4-B 串行完成

PathVQA Validation seed44/data42 epoch5，带短答指令 / 无指令 Overall。E0-A 58.8592 / 60.1694%，较 V1 −1.1344 / −0.7509 pp，两区间均负。E0-B 59.7220 / 60.7286%，较 D2 +0.1598 / −0.3355 pp。E4-B 58.9072 / 60.2972%，较 E0-A +0.0479 / +0.1278 pp，较 V1 −1.0864 / −0.6231 pp。E4-B 可训练参数减少 304128，未证实保分。保留 V1 对照。

提交 088c2f1210e2699ef6129805bce781476961fbf7，run_stage1_e_pathvqa.sh --shutdown。2026-12-18 15:29:17 +08 启动，三组完成时间 19:51:36、次日 00:14:18、04:38:48。各 exit_code=0，shutdown_exit_code=0。阶段一 90/10，读写 3e-4，batch2 累积16，5 epochs 留 3/4/5，split18。E0-A 对 V1 和 E0-B 对 D2 增加最终 Value 逐位置无仿射 LN eps=1e-6。E4-B 对 E0-A 切换为各层合并前权重读逐 Patch 无仿射 LN 的 1024 维特征，摘要 LN 和投影输入随之改变。下方逐组记录实验名、路径、方法、参数、训练指标、峰值显存、权重 SHA256 及 eval_validation（short）和 eval_validation_no_instruction（none）下 epoch_5 结果和 comparisons SHA256。温度0 raw 32 tokens，6259题 832图。核对10份逐题顺序、图、问题、参考、题型、标准化判分及总分，基线采用原归档，保留 V1 既往复测差异说明。log_n 为训练诊断总行数和 epoch 字段严格大于4的行数，med5 是后者各列独立中位数，不作门控和为1或分支因果解读。

```json
{
 "v1": {
  "experiment": "pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44",
  "method": "visual_selection_prefix_p20_v1",
  "git_commit": "cc21d752301c487efd4e8d625d5e047b27dc383f",
  "total_trainable_parameters": 1864963,
  "peak_gpu_memory_bytes": 23078276608,
  "train_metrics": {
   "train_runtime": 12225.5295,
   "train_samples_per_second": 8.038,
   "train_steps_per_second": 0.252,
   "total_flos": 0,
   "train_loss": 0.9549430152458873,
   "epoch": 5
  },
  "dir": "/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629",
  "weights": "fe204f9a0db709a0aa4f8c423f97ee0001b7f4ef6a160e5e01a1ab6ff1bea93c",
  "log_n": [
   154,
   30
  ],
  "med5": {
   "visual_s8_grad_norm": 0.01325,
   "visual_av10_grad_norm": 0.3796135,
   "question_context_grad_norm": 0.0344208,
   "maps_grad_norm": 0.1144436,
   "map5_entropy_norm": 0.8470953,
   "map5_top_mass": 0.046933,
   "layer5_weight": 0.2833697,
   "map11_entropy_norm": 0.879043,
   "map11_top_mass": 0.0268154,
   "layer11_weight": 0.5215956,
   "map17_entropy_norm": 0.821272,
   "map17_top_mass": 0.0389115,
   "layer17_weight": 0.2538344,
   "condition_rms": 2.8588291,
   "offset_rms": 1.5226722
  },
  "short": {
   "overall_accuracy": 59.9936,
   "yes_no_accuracy": 90.976,
   "free_form_accuracy": 29.1002,
   "per_question_type_accuracy": {
    "how": 8.5271,
    "other": 7.1429,
    "what": 23.3516,
    "when": 0,
    "where": 74.3276,
    "why": 4.7619,
    "yes/no": 90.976
   },
   "free_form_question_type_macro_accuracy": 19.6852,
   "clustered_bootstrap": {
    "point_estimate": 59.9936,
    "confidence_level": 0.95,
    "lower": 58.4705,
    "upper": 61.4414,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
   },
   "correct": 3755,
   "sha": "128ad1b987ddb5f76a12e657d5b4099a428af070ceffec6b70f499e037de53e5"
  },
  "none": {
   "overall_accuracy": 60.9203,
   "yes_no_accuracy": 92.576,
   "free_form_accuracy": 29.3555,
   "per_question_type_accuracy": {
    "how": 9.3023,
    "other": 7.1429,
    "what": 23.4301,
    "when": 0,
    "where": 75.7946,
    "why": 0,
    "yes/no": 92.576
   },
   "free_form_question_type_macro_accuracy": 19.2783,
   "clustered_bootstrap": {
    "point_estimate": 60.9203,
    "confidence_level": 0.95,
    "lower": 59.4835,
    "upper": 62.2901,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
   },
   "correct": 3813,
   "sha": "d99171c74bd83b98c5fd30767810969b06b59fb7deb04dae5073e32c0f9c8f62"
  }
 },
 "d2": {
  "experiment": "pathvqa_v1_d2_answer90_stop10_lr3e4_5ep_seed44",
  "method": "visual_selection_prefix_p20_v1_d2",
  "git_commit": "27f994bf6181f78dcd6cd0347db66055b91e65bc",
  "total_trainable_parameters": 1877475,
  "peak_gpu_memory_bytes": 23078508032,
  "train_metrics": {
   "train_runtime": 13706.3699,
   "train_samples_per_second": 7.17,
   "train_steps_per_second": 0.224,
   "total_flos": 0,
   "train_loss": 0.9595323556419311,
   "epoch": 5
  },
  "dir": "/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/D/20261217_162406_11245/d2",
  "weights": "b336f060632ce6c768edc79962f4edd273f943b71d7912b21d843ebf7465e53c",
  "log_n": [
   154,
   30
  ],
  "med5": {
   "visual_s8_grad_norm": 0.0134351,
   "visual_av10_grad_norm": 0.4754148,
   "question_context_grad_norm": 0.0395066,
   "maps_grad_norm": 0.1460012,
   "map5_entropy_norm": 0.6042255,
   "map5_top_mass": 0.1726435,
   "layer5_weight": 0.1875836,
   "map11_entropy_norm": 0.7114936,
   "map11_top_mass": 0.1006067,
   "layer11_weight": 0.4406383,
   "map17_entropy_norm": 0.7567186,
   "map17_top_mass": 0.0602817,
   "layer17_weight": 0.3923162,
   "condition_rms": 3.1068261,
   "offset_rms": 1.2699579
  },
  "short": {
   "overall_accuracy": 59.5622,
   "yes_no_accuracy": 92.16,
   "free_form_accuracy": 27.0581,
   "per_question_type_accuracy": {
    "how": 10.0775,
    "other": 7.1429,
    "what": 22.292,
    "when": 0,
    "where": 64.7922,
    "why": 4.7619,
    "yes/no": 92.16
   },
   "free_form_question_type_macro_accuracy": 18.1777,
   "clustered_bootstrap": {
    "point_estimate": 59.5622,
    "confidence_level": 0.95,
    "lower": 58.1132,
    "upper": 61.024,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
   },
   "correct": 3728,
   "sha": "2732eddb2a1836265b8129d5ed877ebab9c1d4d484849d38eca711e4873a768c"
  },
  "none": {
   "overall_accuracy": 61.0641,
   "yes_no_accuracy": 92.448,
   "free_form_accuracy": 29.7703,
   "per_question_type_accuracy": {
    "how": 10.8527,
    "other": 7.1429,
    "what": 23.5871,
    "when": 0,
    "where": 77.2616,
    "why": 4.7619,
    "yes/no": 92.448
   },
   "free_form_question_type_macro_accuracy": 20.601,
   "clustered_bootstrap": {
    "point_estimate": 61.0641,
    "confidence_level": 0.95,
    "lower": 59.5432,
    "upper": 62.4876,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
   },
   "correct": 3822,
   "sha": "b9c6190dd64f0471f29df4e87a9bf4e7162f709c14f863c04d3c82c4f90d664e"
  }
 },
 "e0a": {
  "experiment": "pathvqa_v1_e0a_answer90_stop10_lr3e4_5ep_seed44",
  "method": "visual_selection_prefix_p20_v1_e0a",
  "git_commit": "088c2f1210e2699ef6129805bce781476961fbf7",
  "total_trainable_parameters": 1864963,
  "peak_gpu_memory_bytes": 23093308928,
  "train_metrics": {
   "train_runtime": 13244.559,
   "train_samples_per_second": 7.42,
   "train_steps_per_second": 0.232,
   "total_flos": 0,
   "train_loss": 0.9878146796497872,
   "epoch": 5
  },
  "dir": "/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/E/20261218_152917_11376/e0a",
  "weights": "69b0c0581c36991f8670d28c98a9af052af18d22f5dc7634b83f567438ab81a2",
  "log_n": [
   154,
   30
  ],
  "med5": {
   "visual_s8_grad_norm": 0.0129292,
   "visual_av10_grad_norm": 0.3985752,
   "question_context_grad_norm": 0.0378642,
   "maps_grad_norm": 0.1148124,
   "map5_entropy_norm": 0.846379,
   "map5_top_mass": 0.0519526,
   "layer5_weight": 0.538336,
   "map11_entropy_norm": 0.7722458,
   "map11_top_mass": 0.0572557,
   "layer11_weight": 0.2421853,
   "map17_entropy_norm": 0.8474855,
   "map17_top_mass": 0.0358914,
   "layer17_weight": 0.2295508,
   "condition_rms": 2.8601744,
   "offset_rms": 1.641254
  },
  "short": {
   "overall_accuracy": 58.8592,
   "yes_no_accuracy": 91.136,
   "free_form_accuracy": 26.6752,
   "per_question_type_accuracy": {
    "how": 8.5271,
    "other": 7.1429,
    "what": 21.1146,
    "when": 0,
    "where": 69.6822,
    "why": 4.7619,
    "yes/no": 91.136
   },
   "free_form_question_type_macro_accuracy": 18.5381,
   "clustered_bootstrap": {
    "point_estimate": 58.8592,
    "confidence_level": 0.95,
    "lower": 57.4062,
    "upper": 60.2683,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
   },
   "correct": 3684,
   "sha": "65d3699c2d7e52d3a45f57795ec27f0aa79fc001a75c0ce9d8b28ec3972b9c88"
  },
  "none": {
   "overall_accuracy": 60.1694,
   "yes_no_accuracy": 91.936,
   "free_form_accuracy": 28.4939,
   "per_question_type_accuracy": {
    "how": 11.6279,
    "other": 7.1429,
    "what": 21.9388,
    "when": 0,
    "where": 77.5061,
    "why": 4.7619,
    "yes/no": 91.936
   },
   "free_form_question_type_macro_accuracy": 20.4963,
   "clustered_bootstrap": {
    "point_estimate": 60.1694,
    "confidence_level": 0.95,
    "lower": 58.6681,
    "upper": 61.6064,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
   },
   "correct": 3766,
   "sha": "18fe4a90a3d11ec30e93ab27b4bfbc2b0ef6fa96bd9f54774b53376b3fe39780"
  }
 },
 "e0b": {
  "experiment": "pathvqa_v1_e0b_answer90_stop10_lr3e4_5ep_seed44",
  "method": "visual_selection_prefix_p20_v1_e0b",
  "git_commit": "088c2f1210e2699ef6129805bce781476961fbf7",
  "total_trainable_parameters": 1877475,
  "peak_gpu_memory_bytes": 23093540352,
  "train_metrics": {
   "train_runtime": 13448.6656,
   "train_samples_per_second": 7.307,
   "train_steps_per_second": 0.229,
   "total_flos": 0,
   "train_loss": 0.9325667178146239,
   "epoch": 5
  },
  "dir": "/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/E/20261218_152917_11376/e0b",
  "weights": "29136d734004610df82af9135bd199979df58d42b812f9b42799997e15afdf21",
  "log_n": [
   154,
   30
  ],
  "med5": {
   "visual_s8_grad_norm": 0.0115763,
   "visual_av10_grad_norm": 0.4234019,
   "question_context_grad_norm": 0.04578,
   "maps_grad_norm": 0.1394182,
   "map5_entropy_norm": 0.5739359,
   "map5_top_mass": 0.1737011,
   "layer5_weight": 0.2898632,
   "map11_entropy_norm": 0.7036913,
   "map11_top_mass": 0.1224956,
   "layer11_weight": 0.4247206,
   "map17_entropy_norm": 0.649465,
   "map17_top_mass": 0.1171963,
   "layer17_weight": 0.2809692,
   "condition_rms": 2.6392936,
   "offset_rms": 1.3507926
  },
  "short": {
   "overall_accuracy": 59.722,
   "yes_no_accuracy": 91.584,
   "free_form_accuracy": 27.9515,
   "per_question_type_accuracy": {
    "how": 9.3023,
    "other": 7.1429,
    "what": 23.0377,
    "when": 0,
    "where": 67.4817,
    "why": 0,
    "yes/no": 91.584
   },
   "free_form_question_type_macro_accuracy": 17.8274,
   "clustered_bootstrap": {
    "point_estimate": 59.722,
    "confidence_level": 0.95,
    "lower": 58.3033,
    "upper": 61.1491,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
   },
   "correct": 3738,
   "sha": "ac22386bdc75331c8e07c057ae3578fd817a1fa6f4220a348d1182fedf122db6"
  },
  "none": {
   "overall_accuracy": 60.7286,
   "yes_no_accuracy": 92.48,
   "free_form_accuracy": 29.0683,
   "per_question_type_accuracy": {
    "how": 9.3023,
    "other": 7.1429,
    "what": 23.3124,
    "when": 0,
    "where": 74.3276,
    "why": 0,
    "yes/no": 92.48
   },
   "free_form_question_type_macro_accuracy": 19.0142,
   "clustered_bootstrap": {
    "point_estimate": 60.7286,
    "confidence_level": 0.95,
    "lower": 59.2973,
    "upper": 62.0977,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
   },
   "correct": 3801,
   "sha": "d6944da2983bb6e9b97a4cfa625f26de038fe1aba68563af7b33e91c7519ed01"
  }
 },
 "e4b": {
  "experiment": "pathvqa_v1_e4b_answer90_stop10_lr3e4_5ep_seed44",
  "method": "visual_selection_prefix_p20_v1_e4b",
  "git_commit": "088c2f1210e2699ef6129805bce781476961fbf7",
  "total_trainable_parameters": 1560835,
  "peak_gpu_memory_bytes": 23130587648,
  "train_metrics": {
   "train_runtime": 13546.9449,
   "train_samples_per_second": 7.254,
   "train_steps_per_second": 0.227,
   "total_flos": 0,
   "train_loss": 0.9487561708155686,
   "epoch": 5
  },
  "dir": "/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/E/20261218_152917_11376/e4b",
  "weights": "d6e1054d84211ef1fc7851d082b8391162a2368938ccf6578c2d57beaeb33897",
  "log_n": [
   154,
   30
  ],
  "med5": {
   "visual_s8_grad_norm": 0.017934,
   "visual_av10_grad_norm": 0.5535697,
   "question_context_grad_norm": 0.0329578,
   "maps_grad_norm": 0.152058,
   "map5_entropy_norm": 0.8450513,
   "map5_top_mass": 0.0448139,
   "layer5_weight": 0.5663205,
   "map11_entropy_norm": 0.5715465,
   "map11_top_mass": 0.1688795,
   "layer11_weight": 0.1543525,
   "map17_entropy_norm": 0.7334859,
   "map17_top_mass": 0.0516058,
   "layer17_weight": 0.2827209,
   "condition_rms": 1.8394226,
   "offset_rms": 1.2461786
  },
  "short": {
   "overall_accuracy": 58.9072,
   "yes_no_accuracy": 90.816,
   "free_form_accuracy": 27.09,
   "per_question_type_accuracy": {
    "how": 10.0775,
    "other": 14.2857,
    "what": 21.4678,
    "when": 0,
    "where": 70.1711,
    "why": 0,
    "yes/no": 90.816
   },
   "free_form_question_type_macro_accuracy": 19.3337,
   "clustered_bootstrap": {
    "point_estimate": 58.9072,
    "confidence_level": 0.95,
    "lower": 57.4518,
    "upper": 60.3765,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
   },
   "correct": 3687,
   "sha": "51f01c05eb3fc0df96cae25ad359c856ae30c10a29092bbcc958bd7914055ad1"
  },
  "none": {
   "overall_accuracy": 60.2972,
   "yes_no_accuracy": 92.064,
   "free_form_accuracy": 28.6216,
   "per_question_type_accuracy": {
    "how": 9.3023,
    "other": 7.1429,
    "what": 22.8414,
    "when": 0,
    "where": 73.8386,
    "why": 0,
    "yes/no": 92.064
   },
   "free_form_question_type_macro_accuracy": 18.8542,
   "clustered_bootstrap": {
    "point_estimate": 60.2972,
    "confidence_level": 0.95,
    "lower": 58.8601,
    "upper": 61.6683,
    "iterations": 2000,
    "seed": 42,
    "image_clusters": 832
   },
   "correct": 3774,
   "sha": "cfc034b31091fad3d42238e05ab87a3950992f6fba337428c680e3d9123b20a0"
  }
 }
}
```

配对差值为前者减后者。按题计权，图片排序，default_rng(42) 按图簇有放回抽 10000 次，百分位 95% CI，固定检查点，探索性多组比较未校正。yn 判断，free 开放，wp/wi 为 What is present? / Where is this?（去首尾空格并小写），rest 为去除两模板。各行依次为题数、基线正确、新模型正确、改对、改错、差值 pp、区间下限、上限。

#### e0a-v1_short

```text
all 6259 3755 3684 222 293 -1.1344 -1.8683 -0.4168
yn 3125 2843 2848 96 91 0.16 -0.7022 1.0365
free 3134 912 836 126 202 -2.425 -3.5889 -1.2924
what 2548 595 538 102 159 -2.237 -3.5388 -0.9445
where 409 304 285 23 42 -4.6455 -8.4863 -0.75
wp 1331 466 413 87 140 -3.982 -6.3862 -1.5765
wi 232 182 175 10 17 -3.0172 -7.3469 1.2932
rest 4696 3107 3096 125 136 -0.2342 -0.9275 0.4671
```

#### e0a-v1_none

```text
all 6259 3813 3766 183 230 -0.7509 -1.4256 -0.0926
yn 3125 2893 2873 73 93 -0.64 -1.4706 0.194
free 3134 920 893 110 137 -0.8615 -1.9004 0.1978
what 2548 597 559 85 123 -1.4914 -2.6922 -0.2442
where 409 310 317 19 12 1.7115 -0.9685 4.388
wp 1331 466 436 69 99 -2.2539 -4.4174 -0.1415
wi 232 188 190 8 6 0.8621 -2.3151 4.0205
rest 4696 3159 3140 106 125 -0.4046 -1.061 0.2547
```

#### e0b-d2_short

```text
all 6259 3728 3738 279 269 0.1598 -0.6218 0.9312
yn 3125 2880 2862 90 108 -0.576 -1.4329 0.2905
free 3134 848 876 189 161 0.8934 -0.4524 2.2216
what 2548 568 587 138 119 0.7457 -0.6428 2.0817
where 409 265 276 47 36 2.6895 -1.6868 7.0177
wp 1331 444 468 124 100 1.8032 -0.6829 4.2443
wi 232 170 166 16 20 -1.7241 -6.867 3.3473
rest 4696 3114 3104 139 149 -0.2129 -0.9036 0.4949
```

#### e0b-d2_none

```text
all 6259 3822 3801 203 224 -0.3355 -1.0086 0.3293
yn 3125 2889 2890 86 85 0.032 -0.8156 0.8651
free 3134 933 911 117 139 -0.702 -1.8072 0.3691
what 2548 601 594 99 106 -0.2747 -1.4383 0.8839
where 409 316 304 16 28 -2.934 -6.1224 0.2381
wp 1331 475 465 76 86 -0.7513 -2.8073 1.3159
wi 232 193 181 6 18 -5.1724 -9.322 -1.25
rest 4696 3154 3155 121 120 0.0213 -0.6428 0.6882
```

#### e4b-e0a_short

```text
all 6259 3684 3687 270 267 0.0479 -0.7181 0.8459
yn 3125 2848 2838 89 99 -0.32 -1.203 0.5657
free 3134 836 849 181 168 0.4148 -0.8508 1.7437
what 2548 538 547 145 136 0.3532 -0.991 1.7565
where 409 285 287 31 29 0.489 -3.1177 4.2821
wp 1331 413 427 134 120 1.0518 -1.4309 3.6479
wi 232 175 181 17 11 2.5862 -1.7316 7.0177
rest 4696 3096 3079 119 136 -0.362 -1.0681 0.3238
```

#### e4b-e0a_none

```text
all 6259 3766 3774 236 228 0.1278 -0.5825 0.856
yn 3125 2873 2877 91 87 0.128 -0.7353 0.9715
free 3134 893 897 145 141 0.1276 -0.9955 1.2954
what 2548 559 582 130 107 0.9027 -0.3983 2.2511
where 409 317 302 12 27 -3.6675 -6.6667 -0.7142
wp 1331 436 459 113 90 1.728 -0.6015 4.1885
wi 232 190 184 4 10 -2.5862 -5.8296 0.4485
rest 4696 3140 3131 119 128 -0.1917 -0.8516 0.4752
```

#### e4b-v1_short

```text
all 6259 3755 3687 248 316 -1.0864 -1.8648 -0.3152
yn 3125 2843 2838 86 91 -0.16 -1.0536 0.7083
free 3134 912 849 162 225 -2.0102 -3.2595 -0.7445
what 2548 595 547 142 190 -1.8838 -3.3227 -0.4288
where 409 304 287 16 33 -4.1565 -7.4662 -0.7831
wp 1331 466 427 128 167 -2.9301 -5.4962 -0.2886
wi 232 182 181 12 13 -0.431 -4.6027 3.7975
rest 4696 3107 3079 108 136 -0.5963 -1.2928 0.0856
```

#### e4b-v1_none

```text
all 6259 3813 3774 204 243 -0.6231 -1.2946 0.0649
yn 3125 2893 2877 67 83 -0.512 -1.2735 0.267
free 3134 920 897 137 160 -0.7339 -1.8809 0.4471
what 2548 597 582 115 130 -0.5887 -1.8439 0.7197
where 409 310 302 18 26 -1.956 -5.0762 1.2107
wp 1331 466 459 99 106 -0.5259 -2.751 1.8096
wi 232 188 184 9 13 -1.7241 -5.6522 2.1645
rest 4696 3159 3131 96 124 -0.5963 -1.2069 0.0214
```

#### e0b-v1_short

```text
all 6259 3755 3738 262 279 -0.2716 -1.0417 0.4905
yn 3125 2843 2862 117 98 0.608 -0.2644 1.5308
free 3134 912 876 145 181 -1.1487 -2.3256 0.062
what 2548 595 587 123 131 -0.314 -1.5906 0.9688
where 409 304 276 19 47 -6.846 -10.67 -3.0093
wp 1331 466 468 108 106 0.1503 -2.1279 2.4409
wi 232 182 166 9 25 -6.8966 -11.7647 -2.1368
rest 4696 3107 3104 145 148 -0.0639 -0.7742 0.661
```

#### e0b-v1_none

```text
all 6259 3813 3801 220 232 -0.1917 -0.8771 0.486
yn 3125 2893 2890 81 84 -0.096 -0.845 0.6757
free 3134 920 911 139 148 -0.2872 -1.4401 0.8157
what 2548 597 594 117 120 -0.1177 -1.3689 1.1206
where 409 310 304 18 24 -1.467 -4.5894 1.659
wp 1331 466 465 94 95 -0.0751 -2.2372 2.0455
wi 232 188 181 5 12 -3.0172 -6.5789 0.4219
rest 4696 3159 3155 121 125 -0.0852 -0.6982 0.5539
```

## PathVQA E4-B F1/F2 配对复测完成

`question_audit_e4b_seed44_epoch5_96`，PathVQA Validation 短答 seed44/data42 epoch5，复用 V1 的 96 图 673 对。E4-B 正常 60.3269%，只换 Query 60.7727%（+0.4458 pp），只换 Gate 52.4517%（−7.8752 pp），全换 52.1545%（−8.1724 pp）。三层 Patch 前10%位置重合率中位数 94.38/97.06/98.75%。门控主导，未证实独立 Value 增强 Query 的准确率贡献。

用户授权一次 GPU，bash run_pathvqa_question_audit.sh e4b，0af865c83d11c90d98c7cae941058cbe3101ca2d，exit_code=0。权重 E/20261218_152917_11376/e4b/checkpoints/epoch_5。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/question_audit_e4b_seed44_epoch5_96/，含 binding.json、summary.json 和逐图记录。固定原始大模型输入和原生路径，三层 Query、层门控或两者换成同图配对问题对应输出。贪心 raw 32 tokens。复核两组权重、配置、归档 SHA256、问题与 donor、网格和判分。E4-B 实际使用 patch 权重，map 为合并后对照。各自 summary 按图聚类 5000 次，paired 统一重算 10000 次 seed42，按题计权，百分位 95% CI，固定训练权重与配对，未校正多重比较。stable 排除任一模型与历史归档不同的题。hits 按 V1、E4-B，依次正常/Query/Gate/全换；effects 为各自三干预减正常，differences 为 E4-B 效应减 V1 效应，gate_minus_query 为 E4-B Gate 减 Query。各三元组为点估计及区间上下限 pp。

```json
{
 "commit": "0af865c83d11c90d98c7cae941058cbe3101ca2d",
 "V1": {
  "overall": {
   "n": 673,
   "images": 96,
   "medians": {
    "gate_tv": 0.31896907,
    "u_cos": 0.87002693,
    "u_rel": 0.6232757,
    "shift_cos": 0.96990516,
    "shift_rel": 0.28023651,
    "q5_cos": 0.93524999,
    "q5_rel": 0.43194363,
    "logits5_cos": 0.89660052,
    "logits5_rel": 0.62648755,
    "z5_cos": 0.99724334,
    "z5_rel": 0.084977843,
    "q11_cos": 0.84630705,
    "q11_rel": 0.59170192,
    "logits11_cos": 0.9669487,
    "logits11_rel": 0.37714952,
    "z11_cos": 0.9984122,
    "z11_rel": 0.06409499,
    "q17_cos": 0.9580292,
    "q17_rel": 0.40040162,
    "logits17_cos": 0.9728633,
    "logits17_rel": 0.26833549,
    "z17_cos": 0.99761303,
    "z17_rel": 0.077157266,
    "patch5_js_bits": 0.035234451,
    "patch5_tv": 0.17620748,
    "patch5_top_overlap": 0.6625,
    "map5_js_bits": 0.025351048,
    "map5_tv": 0.15164451,
    "map5_top_overlap": 0.675,
    "map5_center": 0.036001176,
    "patch11_js_bits": 0.022849083,
    "patch11_tv": 0.14570926,
    "patch11_top_overlap": 0.8375,
    "map11_js_bits": 0.019000053,
    "map11_tv": 0.13257009,
    "map11_top_overlap": 0.8,
    "map11_center": 0.020959005,
    "patch17_js_bits": 0.031813622,
    "patch17_tv": 0.170137,
    "patch17_top_overlap": 0.84117647,
    "map17_js_bits": 0.022468567,
    "map17_tv": 0.14158937,
    "map17_top_overlap": 0.825,
    "map17_center": 0.019076839,
    "query_shift_delta": 0.037072234,
    "gate_shift_delta": 0.28174239,
    "both_shift_delta": 0.28023651
   },
   "archive_mismatch": 21,
   "normal": {
    "accuracy": 60.624071,
    "delta_pp": 0,
    "ci95": [
     0,
     0
    ],
    "gains": 0,
    "losses": 0,
    "changed": 0
   },
   "query": {
    "accuracy": 59.732541,
    "delta_pp": -0.89153046,
    "ci95": [
     -2.3777056,
     0.5356938
    ],
    "gains": 5,
    "losses": 11,
    "changed": 60
   },
   "gate": {
    "accuracy": 50.817236,
    "delta_pp": -9.8068351,
    "ci95": [
     -12.97215,
     -6.8248303
    ],
    "gains": 8,
    "losses": 74,
    "changed": 184
   },
   "both": {
    "accuracy": 49.925706,
    "delta_pp": -10.698366,
    "ci95": [
     -13.910554,
     -7.7160494
    ],
    "gains": 7,
    "losses": 79,
    "changed": 193
   }
  },
  "same_type": {
   "n": 224,
   "images": 84,
   "medians": {
    "gate_tv": 0.78162551,
    "u_cos": 0.0063814406,
    "u_rel": 1.1135547,
    "shift_cos": 0.3592671,
    "shift_rel": 1.0191733,
    "q5_cos": 0.5082194,
    "q5_rel": 0.92136687,
    "logits5_cos": 0.7973605,
    "logits5_rel": 0.75226414,
    "z5_cos": 0.99392427,
    "z5_rel": 0.1158857,
    "q11_cos": 0.44997789,
    "q11_rel": 0.92158347,
    "logits11_cos": 0.96608071,
    "logits11_rel": 0.75110462,
    "z11_cos": 0.99301468,
    "z11_rel": 0.12727474,
    "q17_cos": 0.3363724,
    "q17_rel": 1.1602395,
    "logits17_cos": 0.83111518,
    "logits17_rel": 0.58046234,
    "z17_cos": 0.99323174,
    "z17_rel": 0.12384102,
    "patch5_js_bits": 0.15901756,
    "patch5_tv": 0.37848505,
    "patch5_top_overlap": 0.57242647,
    "map5_js_bits": 0.12167335,
    "map5_tv": 0.33002611,
    "map5_top_overlap": 0.61482558,
    "map5_center": 0.054604113,
    "patch11_js_bits": 0.17153549,
    "patch11_tv": 0.39986061,
    "patch11_top_overlap": 0.8875,
    "map11_js_bits": 0.10818005,
    "map11_tv": 0.31126951,
    "map11_top_overlap": 0.725,
    "map11_center": 0.031989204,
    "patch17_js_bits": 0.14326668,
    "patch17_tv": 0.36432922,
    "patch17_top_overlap": 0.60856331,
    "map17_js_bits": 0.085170269,
    "map17_tv": 0.27442661,
    "map17_top_overlap": 0.55,
    "map17_center": 0.028484662,
    "query_shift_delta": 0.056529567,
    "gate_shift_delta": 1.0022942,
    "both_shift_delta": 1.0191733
   },
   "archive_mismatch": 8,
   "normal": {
    "accuracy": 65.178571,
    "delta_pp": 0,
    "ci95": [
     0,
     0
    ],
    "gains": 0,
    "losses": 0,
    "changed": 0
   },
   "query": {
    "accuracy": 65.625,
    "delta_pp": 0.44642857,
    "ci95": [
     -1.9607843,
     3.0973451
    ],
    "gains": 4,
    "losses": 3,
    "changed": 30
   },
   "gate": {
    "accuracy": 58.482143,
    "delta_pp": -6.6964286,
    "ci95": [
     -11.230448,
     -2.5972344
    ],
    "gains": 3,
    "losses": 18,
    "changed": 63
   },
   "both": {
    "accuracy": 57.142857,
    "delta_pp": -8.0357143,
    "ci95": [
     -12.442495,
     -4.2252035
    ],
    "gains": 1,
    "losses": 19,
    "changed": 65
   }
  },
  "cross_type": {
   "n": 449,
   "images": 92,
   "medians": {
    "gate_tv": 0.29048565,
    "u_cos": 0.87002693,
    "u_rel": 0.59638822,
    "shift_cos": 0.97300561,
    "shift_rel": 0.24252281,
    "q5_cos": 0.9518738,
    "q5_rel": 0.4078604,
    "logits5_cos": 0.91583156,
    "logits5_rel": 0.44276094,
    "z5_cos": 0.99745913,
    "z5_rel": 0.079522215,
    "q11_cos": 0.84630705,
    "q11_rel": 0.57876253,
    "logits11_cos": 0.96927724,
    "logits11_rel": 0.37017703,
    "z11_cos": 0.99877635,
    "z11_rel": 0.053243957,
    "q17_cos": 0.95846905,
    "q17_rel": 0.37967354,
    "logits17_cos": 0.97582726,
    "logits17_rel": 0.25293902,
    "z17_cos": 0.99793334,
    "z17_rel": 0.071673408,
    "patch5_js_bits": 0.031183243,
    "patch5_tv": 0.16718563,
    "patch5_top_overlap": 0.69375,
    "map5_js_bits": 0.022740364,
    "map5_tv": 0.1417111,
    "map5_top_overlap": 0.725,
    "map5_center": 0.034182303,
    "patch11_js_bits": 0.017359734,
    "patch11_tv": 0.12528963,
    "patch11_top_overlap": 0.8375,
    "map11_js_bits": 0.013513088,
    "map11_tv": 0.11308877,
    "map11_top_overlap": 0.825,
    "map11_center": 0.01778554,
    "patch17_js_bits": 0.028349876,
    "patch17_tv": 0.16180412,
    "patch17_top_overlap": 0.85,
    "map17_js_bits": 0.018375397,
    "map17_tv": 0.13179922,
    "map17_top_overlap": 0.8372093,
    "map17_center": 0.017627204,
    "query_shift_delta": 0.033488233,
    "gate_shift_delta": 0.23833129,
    "both_shift_delta": 0.24252281
   },
   "archive_mismatch": 13,
   "normal": {
    "accuracy": 58.351893,
    "delta_pp": 0,
    "ci95": [
     0,
     0
    ],
    "gains": 0,
    "losses": 0,
    "changed": 0
   },
   "query": {
    "accuracy": 56.792873,
    "delta_pp": -1.55902,
    "ci95": [
     -3.0770142,
     -0.22984569
    ],
    "gains": 1,
    "losses": 8,
    "changed": 30
   },
   "gate": {
    "accuracy": 46.993318,
    "delta_pp": -11.358575,
    "ci95": [
     -14.862347,
     -8.0377723
    ],
    "gains": 5,
    "losses": 56,
    "changed": 121
   },
   "both": {
    "accuracy": 46.325167,
    "delta_pp": -12.026726,
    "ci95": [
     -15.531967,
     -8.5714286
    ],
    "gains": 6,
    "losses": 60,
    "changed": 128
   }
  }
 },
 "E4B": {
  "overall": {
   "n": 673,
   "images": 96,
   "medians": {
    "gate_tv": 0.04929417,
    "u_cos": 0.9878496,
    "u_rel": 0.33786818,
    "shift_cos": 0.99832162,
    "shift_rel": 0.070503607,
    "q5_cos": 0.98999981,
    "q5_rel": 0.29921359,
    "logits5_cos": 0.99664676,
    "logits5_rel": 0.29544464,
    "z5_cos": 0.99733173,
    "z5_rel": 0.075221404,
    "q11_cos": 0.99189344,
    "q11_rel": 0.23556224,
    "logits11_cos": 0.99939143,
    "logits11_rel": 0.12243012,
    "z11_cos": 0.99824595,
    "z11_rel": 0.064541034,
    "q17_cos": 0.99099698,
    "q17_rel": 0.2041105,
    "logits17_cos": 0.99990432,
    "logits17_rel": 0.10545227,
    "z17_cos": 0.99978643,
    "z17_rel": 0.022899183,
    "patch5_js_bits": 0.011950493,
    "patch5_tv": 0.10690739,
    "patch5_top_overlap": 0.94375,
    "map5_js_bits": 0.0101161,
    "map5_tv": 0.096679226,
    "map5_top_overlap": 0.91666667,
    "map5_center": 0.019842247,
    "patch11_js_bits": 0.0087881088,
    "patch11_tv": 0.086530447,
    "patch11_top_overlap": 0.97058824,
    "map11_js_bits": 0.007655859,
    "map11_tv": 0.080209821,
    "map11_top_overlap": 0.95,
    "map11_center": 0.026077764,
    "patch17_js_bits": 0.0041069984,
    "patch17_tv": 0.058780879,
    "patch17_top_overlap": 0.9875,
    "map17_js_bits": 0.0032010078,
    "map17_tv": 0.052946936,
    "map17_top_overlap": 0.975,
    "map17_center": 0.0061630621,
    "query_shift_delta": 0.029005373,
    "gate_shift_delta": 0.063426591,
    "both_shift_delta": 0.070503607
   },
   "archive_mismatch": 0,
   "normal": {
    "accuracy": 60.326895,
    "delta_pp": 0,
    "ci95": [
     0,
     0
    ],
    "gains": 0,
    "losses": 0,
    "changed": 0
   },
   "query": {
    "accuracy": 60.77266,
    "delta_pp": 0.44576523,
    "ci95": [
     -0.83916084,
     1.5407788
    ],
    "gains": 8,
    "losses": 5,
    "changed": 60
   },
   "gate": {
    "accuracy": 52.451709,
    "delta_pp": -7.8751857,
    "ci95": [
     -10.518524,
     -5.3939795
    ],
    "gains": 7,
    "losses": 60,
    "changed": 174
   },
   "both": {
    "accuracy": 52.154532,
    "delta_pp": -8.1723626,
    "ci95": [
     -10.719888,
     -5.7400591
    ],
    "gains": 8,
    "losses": 63,
    "changed": 180
   }
  },
  "same_type": {
   "n": 224,
   "images": 84,
   "medians": {
    "gate_tv": 0.78243619,
    "u_cos": 0.19499402,
    "u_rel": 0.98881045,
    "shift_cos": 0.26313966,
    "shift_rel": 1.0325557,
    "q5_cos": 0.69836639,
    "q5_rel": 0.8771258,
    "logits5_cos": 0.97886461,
    "logits5_rel": 0.84009546,
    "z5_cos": 0.9738332,
    "z5_rel": 0.22865804,
    "q11_cos": 0.68580298,
    "q11_rel": 0.76237381,
    "logits11_cos": 0.96559613,
    "logits11_rel": 0.5099259,
    "z11_cos": 0.99377946,
    "z11_rel": 0.11146395,
    "q17_cos": 0.80682609,
    "q17_rel": 0.62357327,
    "logits17_cos": 0.9989263,
    "logits17_rel": 0.18759988,
    "z17_cos": 0.99954193,
    "z17_rel": 0.033128269,
    "patch5_js_bits": 0.22704411,
    "patch5_tv": 0.46816146,
    "patch5_top_overlap": 0.840625,
    "map5_js_bits": 0.145648,
    "map5_tv": 0.37285744,
    "map5_top_overlap": 0.85641026,
    "map5_center": 0.058741804,
    "patch11_js_bits": 0.1118679,
    "patch11_tv": 0.29035494,
    "patch11_top_overlap": 0.840625,
    "map11_js_bits": 0.080350876,
    "map11_tv": 0.22034788,
    "map11_top_overlap": 0.825,
    "map11_center": 0.042894347,
    "patch17_js_bits": 0.014661789,
    "patch17_tv": 0.10716294,
    "patch17_top_overlap": 0.96966912,
    "map17_js_bits": 0.011180401,
    "map17_tv": 0.094658997,
    "map17_top_overlap": 0.96397516,
    "map17_center": 0.0069919971,
    "query_shift_delta": 0.052176949,
    "gate_shift_delta": 1.008655,
    "both_shift_delta": 1.0325557
   },
   "archive_mismatch": 0,
   "normal": {
    "accuracy": 65.625,
    "delta_pp": 0,
    "ci95": [
     0,
     0
    ],
    "gains": 0,
    "losses": 0,
    "changed": 0
   },
   "query": {
    "accuracy": 65.625,
    "delta_pp": 0,
    "ci95": [
     -1.2876924,
     1.3100437
    ],
    "gains": 1,
    "losses": 1,
    "changed": 21
   },
   "gate": {
    "accuracy": 59.821429,
    "delta_pp": -5.8035714,
    "ci95": [
     -9.1796901,
     -2.7522936
    ],
    "gains": 1,
    "losses": 14,
    "changed": 58
   },
   "both": {
    "accuracy": 59.375,
    "delta_pp": -6.25,
    "ci95": [
     -9.8959623,
     -3.1530645
    ],
    "gains": 1,
    "losses": 15,
    "changed": 59
   }
  },
  "cross_type": {
   "n": 449,
   "images": 92,
   "medians": {
    "gate_tv": 0.042608425,
    "u_cos": 0.99062393,
    "u_rel": 0.30515015,
    "shift_cos": 0.99855234,
    "shift_rel": 0.061291173,
    "q5_cos": 0.99210631,
    "q5_rel": 0.26805833,
    "logits5_cos": 0.99803051,
    "logits5_rel": 0.2767607,
    "z5_cos": 0.9985113,
    "z5_rel": 0.0561051,
    "q11_cos": 0.99500992,
    "q11_rel": 0.21835336,
    "logits11_cos": 0.99956302,
    "logits11_rel": 0.10850097,
    "z11_cos": 0.99854539,
    "z11_rel": 0.058169484,
    "q17_cos": 0.99306087,
    "q17_rel": 0.19830154,
    "logits17_cos": 0.999922,
    "logits17_rel": 0.098981388,
    "z17_cos": 0.99981127,
    "z17_rel": 0.021023169,
    "patch5_js_bits": 0.0071668625,
    "patch5_tv": 0.081167147,
    "patch5_top_overlap": 0.95833333,
    "map5_js_bits": 0.0056419373,
    "map5_tv": 0.0741781,
    "map5_top_overlap": 0.93023256,
    "map5_center": 0.013254063,
    "patch11_js_bits": 0.0078697205,
    "patch11_tv": 0.077517152,
    "patch11_top_overlap": 0.975,
    "map11_js_bits": 0.0066509247,
    "map11_tv": 0.07291013,
    "map11_top_overlap": 0.95348837,
    "map11_center": 0.023252951,
    "patch17_js_bits": 0.0040006638,
    "patch17_tv": 0.058184989,
    "patch17_top_overlap": 0.9875,
    "map17_js_bits": 0.0031905174,
    "map17_tv": 0.051242653,
    "map17_top_overlap": 0.975,
    "map17_center": 0.0061630621,
    "query_shift_delta": 0.024752034,
    "gate_shift_delta": 0.059809718,
    "both_shift_delta": 0.061291173
   },
   "archive_mismatch": 0,
   "normal": {
    "accuracy": 57.683742,
    "delta_pp": 0,
    "ci95": [
     0,
     0
    ],
    "gains": 0,
    "losses": 0,
    "changed": 0
   },
   "query": {
    "accuracy": 58.351893,
    "delta_pp": 0.66815145,
    "ci95": [
     -0.68185701,
     1.9313305
    ],
    "gains": 7,
    "losses": 4,
    "changed": 39
   },
   "gate": {
    "accuracy": 48.775056,
    "delta_pp": -8.908686,
    "ci95": [
     -12.100976,
     -5.7848377
    ],
    "gains": 6,
    "losses": 46,
    "changed": 116
   },
   "both": {
    "accuracy": 48.552339,
    "delta_pp": -9.1314031,
    "ci95": [
     -12.351613,
     -6.0321335
    ],
    "gains": 7,
    "losses": 48,
    "changed": 121
   }
  }
 },
 "paired": {
  "overall": {
   "n": 673,
   "images": 96,
   "hits": [
    [
     408,
     402,
     342,
     336
    ],
    [
     406,
     409,
     353,
     351
    ]
   ],
   "effects": [
    [
     [
      -0.8915,
      -2.3565,
      0.4666
     ],
     [
      -9.8068,
      -12.9433,
      -6.818
     ],
     [
      -10.6984,
      -13.9092,
      -7.7253
     ]
    ],
    [
     [
      0.4458,
      -0.804,
      1.5385
     ],
     [
      -7.8752,
      -10.5016,
      -5.3375
     ],
     [
      -8.1724,
      -10.7256,
      -5.7057
     ]
    ]
   ],
   "differences": [
    [
     1.3373,
     -0.3008,
     3
    ],
    [
     1.9316,
     -0.458,
     4.362
    ],
    [
     2.526,
     0.412,
     4.8246
    ]
   ],
   "gate_minus_query": [
    -8.321,
    -11.0632,
    -5.6801
   ]
  },
  "same_type": {
   "n": 224,
   "images": 84,
   "hits": [
    [
     146,
     147,
     131,
     128
    ],
    [
     147,
     147,
     134,
     133
    ]
   ],
   "effects": [
    [
     [
      0.4464,
      -2.1165,
      3.139
     ],
     [
      -6.6964,
      -11.2246,
      -2.521
     ],
     [
      -8.0357,
      -12.5,
      -4.2194
     ]
    ],
    [
     [
      0,
      -1.2931,
      1.3158
     ],
     [
      -5.8036,
      -9.2513,
      -2.7998
     ],
     [
      -6.25,
      -9.8662,
      -3.1369
     ]
    ]
   ],
   "differences": [
    [
     -0.4464,
     -3.3613,
     2.3697
    ],
    [
     0.8929,
     -2.4393,
     4.1667
    ],
    [
     1.7857,
     -0.9091,
     4.6083
    ]
   ],
   "gate_minus_query": [
    -5.8036,
    -9.434,
    -2.521
   ]
  },
  "cross_type": {
   "n": 449,
   "images": 92,
   "hits": [
    [
     262,
     255,
     211,
     208
    ],
    [
     259,
     262,
     219,
     218
    ]
   ],
   "effects": [
    [
     [
      -1.559,
      -3.0769,
      -0.2257
     ],
     [
      -11.3586,
      -14.8937,
      -8.0644
     ],
     [
      -12.0267,
      -15.6449,
      -8.6283
     ]
    ],
    [
     [
      0.6682,
      -0.6849,
      1.9355
     ],
     [
      -8.9087,
      -12.0834,
      -5.8035
     ],
     [
      -9.1314,
      -12.3318,
      -6.0811
     ]
    ]
   ],
   "differences": [
    [
     2.2272,
     0.6424,
     4.0285
    ],
    [
     2.4499,
     -0.2476,
     5.3366
    ],
    [
     2.8953,
     0.211,
     5.7906
    ]
   ],
   "gate_minus_query": [
    -9.5768,
    -12.7022,
    -6.5315
   ]
  },
  "yes/no": {
   "n": 333,
   "images": 93,
   "hits": [
    [
     301,
     300,
     287,
     285
    ],
    [
     303,
     302,
     290,
     289
    ]
   ],
   "effects": [
    [
     [
      -0.3003,
      -1.303,
      0.637
     ],
     [
      -4.2042,
      -7.0175,
      -1.5625
     ],
     [
      -4.8048,
      -7.879,
      -2.029
     ]
    ],
    [
     [
      -0.3003,
      -0.9317,
      0
     ],
     [
      -3.9039,
      -6.4706,
      -1.661
     ],
     [
      -4.2042,
      -6.8323,
      -1.8632
     ]
    ]
   ],
   "differences": [
    [
     0,
     -1.2195,
     1.194
    ],
    [
     0.3003,
     -1.613,
     2.2365
    ],
    [
     0.6006,
     -1.4706,
     2.6866
    ]
   ],
   "gate_minus_query": [
    -3.6036,
    -6.2696,
    -1.1905
   ]
  },
  "what": {
   "n": 273,
   "images": 94,
   "hits": [
    [
     66,
     64,
     34,
     31
    ],
    [
     68,
     70,
     40,
     39
    ]
   ],
   "effects": [
    [
     [
      -0.7326,
      -3.7659,
      2.0162
     ],
     [
      -11.7216,
      -17.0371,
      -6.81
     ],
     [
      -12.8205,
      -17.949,
      -8.2734
     ]
    ],
    [
     [
      0.7326,
      -1.5211,
      3.0192
     ],
     [
      -10.2564,
      -14.8857,
      -5.8824
     ],
     [
      -10.6227,
      -14.9813,
      -6.5972
     ]
    ]
   ],
   "differences": [
    [
     1.4652,
     -1.5529,
     4.8874
    ],
    [
     1.4652,
     -2.0979,
     5.2817
    ],
    [
     2.1978,
     -0.7273,
     5.4689
    ]
   ],
   "gate_minus_query": [
    -10.989,
    -15.8673,
    -6.415
   ]
  },
  "where": {
   "n": 52,
   "images": 52,
   "hits": [
    [
     40,
     38,
     20,
     19
    ],
    [
     35,
     37,
     23,
     23
    ]
   ],
   "effects": [
    [
     [
      -3.8462,
      -9.6154,
      0
     ],
     [
      -38.4615,
      -51.9231,
      -25
     ],
     [
      -40.3846,
      -53.8462,
      -25
     ]
    ],
    [
     [
      3.8462,
      0,
      9.6154
     ],
     [
      -23.0769,
      -36.5385,
      -11.5385
     ],
     [
      -23.0769,
      -36.5385,
      -9.6154
     ]
    ]
   ],
   "differences": [
    [
     7.6923,
     1.9231,
     15.3846
    ],
    [
     15.3846,
     1.9231,
     30.7692
    ],
    [
     17.3077,
     0,
     34.6154
    ]
   ],
   "gate_minus_query": [
    -26.9231,
    -40.3846,
    -13.4615
   ]
  },
  "stable": {
   "n": 652,
   "images": 96,
   "hits": [
    [
     408,
     401,
     341,
     335
    ],
    [
     406,
     409,
     353,
     351
    ]
   ],
   "effects": [
    [
     [
      -1.0736,
      -2.5603,
      0.3101
     ],
     [
      -10.2761,
      -13.4552,
      -7.2508
     ],
     [
      -11.1963,
      -14.4526,
      -8.183
     ]
    ],
    [
     [
      0.4601,
      -0.8346,
      1.5899
     ],
     [
      -8.1288,
      -10.8065,
      -5.5374
     ],
     [
      -8.4356,
      -11.0484,
      -5.9089
     ]
    ]
   ],
   "differences": [
    [
     1.5337,
     -0.1447,
     3.2303
    ],
    [
     2.1472,
     -0.3126,
     4.6474
    ],
    [
     2.7607,
     0.5796,
     5.1072
    ]
   ],
   "gate_minus_query": [
    -8.589,
    -11.4022,
    -5.8824
   ]
  }
 }
}
```

补充探索，各模型门控 TV 的 P25/P50/P75/P90，按 TV 从小到大四等分的题数和只换门控净少答对数，题型及对应计数。
```json
{"v1": [[0.025644587352871895, 0.31896907091140747, 0.8938214778900146, 0.948066234588623], [[169, 0], [168, -1], [168, 27], [168, 40]], [["yes/no", 333, 14], ["what", 273, 32], ["where", 52, 20]]], "e4b": [[0.007947146892547607, 0.04929416999220848, 0.8380457162857056, 0.8651805996894838], [[169, 0], [168, -2], [168, 22], [168, 33]], [["yes/no", 333, 13], ["what", 273, 28], ["where", 52, 12]]]}

```

## Question Encoder 梯度分解首次运行失败

PathVQA question_grad_seed44_train256，V1 seed44/data42 epoch3 首次运行提交 618bf48，在首组 32 题完成前触发梯度校验，exit_code=1，无完整统计或准确率。摘要及编码器参数的闭合相对误差分别 4.16203e−8、1.253312e−4，后者超过 1e−4。 训练集固定256图，逐题答案90/10损失。失败样本 loss 0.004755638。输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/question_grad_seed44_train256/`。D2 和 E4-B 未执行。

## Question Encoder 梯度分解精度修正后完成

PathVQA `question_grad_seed44_train256_strict` 成功，V1、D2、E4-B 第五轮编码器参数逐题 Gate/合并 Query 梯度范数比中位数 2.1462、2.9875、1.5508；每32题平均后中位数 4.4655、3.2659、2.5331。V1 与 E4-B 的 What 题分别 0.48753、0.21212，Where 题 2.97、5.6852。门控影响随模型和题型变化，未证明普遍冲突或写入瓶颈。

单次重跑授权，提交 ad633aa，stage=completed exit_code=0。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/question_grad_seed44_train256_strict/，sample.json、run.log、{v1,d2,e4b}_{3,4,5}.json。seed44/data42，阶段一 V1、D2、E4-B 同一批训练集 256 张不同图各一题，每组32题中14 yes/no、12 what、4 where、2 rest。9个检查点逐项核验样本ID与权重 SHA256，eval 模式，关闭 TF32，答案90/10逐题损失，等权平均模拟32题累积。无生成、准确率、优化器或更新。四路反传结果之和对正常梯度的误差范数除以四路范数和，最大值见 closure（摘要、参数）。各自的训练目录均在阶段一，分别 pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629、D/20261217_162406_11245/d2、E/20261218_152917_11376/e4b，下属 checkpoints/epoch_{3,4,5}。

encoder、u、模块、题型和 batch 数组依次为范数比 G/Q 中位数、G 与 Q 余弦中位数、负余弦百分比、合力范数占两路范数和比例中位数、总与 Q 和总与 G 余弦中位数、总与 Q 和总与 G 负余弦百分比、G 大于 Q 百分比。Q 为三个 Query 梯度的向量和。batch_ratios 为8组原始比值；pairs 为 Gate 对 5/11/17 及 5-11、5-17、11-17 的余弦中位数，norm 为 G/5/11/17/Q/总各范数中位数；cancel 为 Q 范数占三路范数和的中位数；share 为模块对编码器 G/Q/总的平方范数占比中位数；counts 为 G 大于 Q、总与 Q 负余弦的计数。loss 为抽样平均。单样本和分组估计均为描述性数据。
```json
{"d2_3":{"sha":"da78286947ccd5f5685ec6424dd05c26c0a28cb7ca41f80c2d57d8da2c8eaf89","commit":"ad633aaefefb8303fe44d63c27964a273731210b","closure":[5.786906243088197e-8,0.000001204571162816137],"loss":0.91649,"encoder":[3.5741,0.0059362,49.219,0.82904,0.39432,0.96715,17.188,0.78125,91.016],"u":[3.494,0.011377,46.875,0.82167,0.39151,0.96135,12.891,0.78125,90.625],"text_projection":[3.6944,0.013588,48.047,0.82804,0.38176,0.96849,17.969,1.9531,90.625],"question_depthwise":[3.0332,-0.049263,57.031,0.82586,0.37398,0.96452,22.266,3.125,86.328],"question_pointwise":[3.534,0.03118,47.656,0.82572,0.39374,0.96408,12.891,0.78125,91.406],"question_norm":[5.7986,-0.48261,52.734,0.95287,0.68512,0.99996,47.266,5.0781,88.281],"question_pool":[5.9262,-0.52426,52.344,0.95418,0.63275,0.99997,46.875,5.0781,88.281],"batch":[3.5605,0.043164,37.5,0.80466,0.48951,0.95931,25,0,100],"batch_ratios":[7.8964,4.3436,1.0643,1.9623,6.0893,2.7773,4.6182,1.258],"yes/no":[3.8489,-0.049544,55.357,0.82904,0.32195,0.97424,25.893,0,91.964],"what":[3.0868,0.021741,45.833,0.81503,0.45054,0.95504,8.3333,1.0417,88.542],"where":[4.0163,0.10971,37.5,0.83824,0.50286,0.97591,9.375,3.125,93.75],"rest":[6.7981,0.019993,50,0.89562,0.21007,0.99152,25,0,93.75],"encoder_pairs":[-0.019019,0.017935,0.044584,0.060607,0.08762,0.034591],"encoder_norm":[0.063973,0.0051426,0.0036364,0.00091391,0.019035,0.07033],"u_pairs":[-0.00029698,0.019054,0.040021,0.060788,0.08871,0.020085],"u_norm":[0.021382,0.0018334,0.001422,0.00028811,0.0071592,0.026265],"single_cancel":0.79349,"single_share":{"text_projection":[0.094356,0.081035,0.092149],"question_pool":[0.034126,0.01001,0.030244]},"single_counts":[233,44],"acc_cancel":0.62498,"acc_share":{"text_projection":[0.11468,0.12824,0.11304],"question_pool":[0.21363,0.028739,0.20459]},"acc_counts":[8,2]}}
{"d2_4":{"sha":"693aedd445cd874a44f59b0191dd10bc6a25b8fe6a9cd503493a03f40beb5d21","commit":"ad633aaefefb8303fe44d63c27964a273731210b","closure":[5.4444754482574353e-8,0.0000012657804973059683],"loss":0.80862,"encoder":[3.3967,0.0014275,49.219,0.83561,0.40635,0.96636,15.625,2.3438,87.109],"u":[3.3146,0.012188,46.484,0.8246,0.39413,0.96232,8.9844,1.9531,86.719],"text_projection":[3.5344,0.01616,47.266,0.83735,0.4013,0.96892,13.672,1.9531,87.109],"question_depthwise":[3.1666,-0.076887,55.859,0.81643,0.39958,0.96301,20.703,3.5156,83.203],"question_pointwise":[3.3568,0.022025,45.312,0.82775,0.3948,0.96371,9.375,1.9531,86.719],"question_norm":[4.0129,-0.32347,51.172,0.94148,0.72207,0.99992,42.578,7.4219,87.891],"question_pool":[4.6406,-0.27034,51.953,0.94227,0.69362,0.99993,43.359,7.0312,87.891],"batch":[2.3661,-0.10309,62.5,0.74753,0.41261,0.92757,12.5,0,87.5],"batch_ratios":[6.0444,3.1127,0.57337,2.7712,1.2028,2.3402,2.0348,2.392],"yes/no":[3.5343,-0.0070365,50,0.8391,0.40635,0.97284,17.857,2.6786,89.286],"what":[3.1372,-0.0051756,50,0.81528,0.40875,0.95005,12.5,3.125,84.375],"where":[4.0765,0.10356,40.625,0.86617,0.5054,0.97446,12.5,0,84.375],"rest":[4.247,-0.055288,56.25,0.84143,0.34124,0.97605,25,0,93.75],"encoder_pairs":[-0.016805,0.0073671,0.0080625,0.026325,0.099801,0.0026861],"encoder_norm":[0.079971,0.0064921,0.0032346,0.00092264,0.021787,0.092666],"u_pairs":[-0.0083817,0.012386,0.01217,0.039573,0.14249,0.021735],"u_norm":[0.028,0.0023992,0.0013001,0.00027393,0.0083847,0.032772],"single_cancel":0.78619,"single_share":{"text_projection":[0.090271,0.077559,0.084704],"question_pool":[0.038286,0.010939,0.024872]},"single_counts":[223,40],"acc_cancel":0.62148,"acc_share":{"text_projection":[0.10727,0.11719,0.10909],"question_pool":[0.070256,0.012644,0.04908]},"acc_counts":[7,1]}}
{"d2_5":{"sha":"b336f060632ce6c768edc79962f4edd273f943b71d7912b21d843ebf7465e53c","commit":"ad633aaefefb8303fe44d63c27964a273731210b","closure":[5.739188324582756e-8,0.000001132678903559281],"loss":0.71251,"encoder":[2.9875,-0.0092823,51.953,0.8207,0.42015,0.95658,14.844,1.1719,83.594],"u":[2.8742,0.012404,48.047,0.81484,0.41743,0.95222,9.7656,1.1719,83.594],"text_projection":[3.1273,0.012344,48.438,0.82042,0.42192,0.96013,13.672,1.1719,83.594],"question_depthwise":[2.6785,-0.023015,51.562,0.80463,0.48199,0.95506,23.047,1.9531,79.688],"question_pointwise":[2.9114,0.01693,44.922,0.81999,0.41668,0.95424,9.7656,0.78125,83.984],"question_norm":[4.0315,-0.24988,51.953,0.93911,0.78835,0.9999,41.016,8.2031,84.375],"question_pool":[4.1586,-0.30234,52.734,0.9396,0.73855,0.99991,41.797,8.5938,84.375],"batch":[3.2659,-0.041822,62.5,0.81184,0.30002,0.95666,0,0,87.5],"batch_ratios":[3.8903,3.2444,0.4913,4.7852,2.0044,6.849,3.2874,2.426],"yes/no":[3.0986,-0.022434,54.464,0.8316,0.37827,0.96926,20.536,0,85.714],"what":[2.5349,-0.018199,53.125,0.80093,0.44031,0.93806,10.417,2.0833,81.25],"where":[3.1229,0.048157,34.375,0.84437,0.47744,0.95909,3.125,3.125,84.375],"rest":[3.5924,-0.0482,62.5,0.80062,0.37656,0.96879,25,0,81.25],"encoder_pairs":[0.011954,0.016444,0.022524,0.1279,0.095956,-0.14574],"encoder_norm":[0.052546,0.0053002,0.0025754,0.00054702,0.020217,0.061675],"u_pairs":[0.010755,0.026333,0.032226,0.14123,0.1357,-0.12251],"u_norm":[0.018859,0.0020512,0.0010358,0.00017586,0.0070003,0.023979],"single_cancel":0.79886,"single_share":{"text_projection":[0.088753,0.078443,0.086558],"question_pool":[0.038577,0.010284,0.026462]},"single_counts":[214,38],"acc_cancel":0.63398,"acc_share":{"text_projection":[0.10177,0.15625,0.10478],"question_pool":[0.091774,0.013485,0.077759]},"acc_counts":[7,0]}}
{"e4b_3":{"sha":"1388a63bfde11b3607974be90a978c74b5781da45233f3c2a4640eaec3dfede1","commit":"ad633aaefefb8303fe44d63c27964a273731210b","closure":[6.029234356219604e-8,0.0000019907345176761737],"loss":0.93684,"encoder":[1.5337,0.13188,41.406,0.88294,0.72175,0.9075,6.25,17.969,56.25],"u":[1.1699,0.1176,40.625,0.8748,0.76083,0.82003,3.9062,17.188,53.125],"text_projection":[1.5065,0.17589,42.188,0.89335,0.74197,0.89485,6.25,17.969,55.078],"question_depthwise":[1.2886,0.12207,41.016,0.87422,0.81101,0.85825,7.8125,17.969,53.516],"question_pointwise":[1.432,0.12045,41.016,0.8807,0.72624,0.86154,5.0781,17.578,55.469],"question_norm":[2.7465,0.29632,46.094,0.9613,0.98674,0.99946,25.781,18.75,60.156],"question_pool":[2.6183,0.38546,44.922,0.96716,0.98517,0.99943,24.609,18.359,60.156],"batch":[1.4327,0.0065947,50,0.71961,0.55462,0.86833,12.5,0,87.5],"batch_ratios":[1.1146,1.503,3.3299,1.2685,1.9877,1.3624,0.76531,9.5437],"yes/no":[1.0855,0.10808,45.536,0.87582,0.76904,0.91312,7.1429,18.75,53.571],"what":[0.29329,0.11281,43.75,0.89827,0.96128,0.59648,5.2083,26.042,43.75],"where":[5.6654,0.24958,21.875,0.89053,0.47922,0.986,9.375,0,96.875],"rest":[1.9218,0.1378,37.5,0.79842,0.62682,0.90519,0,0,68.75],"encoder_pairs":[0.095451,0.22852,0.027529,-0.046805,0.12969,0.040049],"encoder_norm":[0.016628,0.0047313,0.00036532,0.0004141,0.023121,0.0539],"u_pairs":[0.083865,0.20608,-0.01724,-0.028166,0.12986,0.076322],"u_norm":[0.0034707,0.0017566,0.000091224,0.00011551,0.0080803,0.016355],"single_cancel":0.93052,"single_share":{"text_projection":[0.093722,0.088129,0.10364],"question_pool":[0.046479,0.011264,0.023716]},"single_counts":[144,16],"acc_cancel":0.75733,"acc_share":{"text_projection":[0.076276,0.075163,0.081436],"question_pool":[0.14182,0.059177,0.27392]},"acc_counts":[7,1]}}
{"e4b_4":{"sha":"0bd666a77ff411a1d7821744d478df020073d9119a9e2c3292ab0ec78efc0d4e","commit":"ad633aaefefb8303fe44d63c27964a273731210b","closure":[6.202900948437673e-8,0.000002290877091581933],"loss":0.8204,"encoder":[1.546,0.13153,39.453,0.88239,0.73614,0.90155,8.5938,17.188,56.25],"u":[1.4588,0.12336,39.062,0.87588,0.7656,0.84249,5.4688,16.406,53.906],"text_projection":[1.6306,0.12879,39.453,0.88611,0.74998,0.90112,8.9844,17.578,57.031],"question_depthwise":[1.3484,0.13687,40.625,0.87699,0.76239,0.85499,9.7656,16.797,55.078],"question_pointwise":[1.5005,0.10631,38.672,0.87776,0.74567,0.87557,7.4219,16.406,54.688],"question_norm":[2.5679,0.32622,46.484,0.95967,0.98514,0.99927,25,20.312,61.719],"question_pool":[2.6763,0.39163,46.094,0.95472,0.98349,0.99934,23.828,20.312,62.109],"batch":[1.5462,-0.026854,62.5,0.75478,0.5722,0.8322,0,12.5,87.5],"batch_ratios":[3.2285,1.2807,1.6105,1.2408,0.36928,3.7926,1.4818,4.6223],"yes/no":[1.4466,0.14142,39.286,0.85451,0.7434,0.91363,11.607,13.393,54.464],"what":[0.32276,0.076843,45.833,0.88445,0.96376,0.56624,3.125,30.208,36.458],"where":[5.5184,0.35682,25,0.91182,0.4966,0.98801,15.625,0,100],"rest":[3.6606,0.12044,31.25,0.82956,0.37047,0.96567,6.25,0,100],"encoder_pairs":[0.019063,0.32163,0.0013842,-0.060027,0.094094,0.053756],"encoder_norm":[0.01702,0.0044336,0.00033201,0.00025157,0.028462,0.065032],"u_pairs":[0.03595,0.28829,-0.039567,-0.036303,0.093099,0.024052],"u_norm":[0.0039832,0.0014668,0.000079749,0.000093983,0.009683,0.019631],"single_cancel":0.92543,"single_share":{"text_projection":[0.089743,0.093565,0.096986],"question_pool":[0.045484,0.01283,0.02337]},"single_counts":[144,22],"acc_cancel":0.73578,"acc_share":{"text_projection":[0.080162,0.10331,0.11604],"question_pool":[0.13061,0.16044,0.15598]},"acc_counts":[7,0]}}
{"e4b_5":{"sha":"d6e1054d84211ef1fc7851d082b8391162a2368938ccf6578c2d57beaeb33897","commit":"ad633aaefefb8303fe44d63c27964a273731210b","closure":[5.5400764864543817e-8,0.0000016505807707289932],"loss":0.73489,"encoder":[1.5508,0.12094,42.188,0.88048,0.72161,0.91986,8.9844,17.969,58.594],"u":[1.3892,0.10338,42.188,0.88017,0.75731,0.8653,8.2031,18.359,54.688],"text_projection":[1.5889,0.11768,40.625,0.88528,0.72358,0.9027,8.2031,17.578,56.641],"question_depthwise":[1.3333,0.09957,43.359,0.8866,0.7712,0.85518,10.547,17.188,55.078],"question_pointwise":[1.446,0.10061,42.578,0.87888,0.7289,0.87405,8.2031,17.969,55.859],"question_norm":[2.2277,0.34647,45.312,0.96386,0.98893,0.99935,23.047,19.922,62.109],"question_pool":[2.2935,0.43273,44.141,0.96615,0.9852,0.99912,22.656,20.312,62.109],"batch":[2.5331,0.057002,50,0.80719,0.40723,0.93255,12.5,0,100],"batch_ratios":[1.1617,2.1914,2.8748,2.152,4.7577,1.6527,3.1597,4.7124],"yes/no":[1.485,0.16538,37.5,0.86481,0.72563,0.93778,10.714,14.286,58.929],"what":[0.21212,-0.039362,54.167,0.89801,0.98016,0.59382,5.2083,31.25,40.625],"where":[5.6852,0.17022,28.125,0.91135,0.38735,0.99023,15.625,0,96.875],"rest":[2.6672,0.21275,31.25,0.84837,0.53117,0.94987,6.25,0,87.5],"encoder_pairs":[0.11105,0.19404,0.0057087,-0.017658,-0.0032056,0.10028],"encoder_norm":[0.0085916,0.0028346,0.00015353,0.00016763,0.020733,0.044588],"u_pairs":[0.091204,0.18956,-0.047675,-0.01211,0.047384,-0.048583],"u_norm":[0.0019929,0.00090556,0.000044,0.000054911,0.0072138,0.015013],"single_cancel":0.92672,"single_share":{"text_projection":[0.084834,0.088341,0.095386],"question_pool":[0.053962,0.016251,0.027257]},"single_counts":[150,23],"acc_cancel":0.65644,"acc_share":{"text_projection":[0.088008,0.14306,0.081247],"question_pool":[0.099945,0.081345,0.055765]},"acc_counts":[8,1]}}
{"v1_3":{"sha":"14d987b33b88e9efdbfe4c207580f1e9b469bf1982f35558fec4d082e99e49d0","commit":"ad633aaefefb8303fe44d63c27964a273731210b","closure":[5.8035432459746517e-8,0.000001276692159990489],"loss":0.90426,"encoder":[1.9959,0.088711,38.672,0.87425,0.66606,0.92708,7.8125,10.156,61.719],"u":[1.3122,0.075715,41.406,0.85255,0.66278,0.8348,5.8594,8.2031,54.297],"text_projection":[1.9482,0.10686,37.109,0.88277,0.65531,0.93049,8.5938,10.156,60.938],"question_depthwise":[1.5611,-0.0086149,50.391,0.85807,0.70065,0.89134,14.062,9.7656,58.984],"question_pointwise":[1.6387,0.080495,37.891,0.86929,0.66074,0.89792,6.25,9.7656,58.984],"question_norm":[3.2572,0.76305,42.188,0.99196,0.98056,0.99993,28.516,12.109,67.969],"question_pool":[3.3224,0.76605,41.016,0.99219,0.98009,0.99992,28.516,12.109,68.359],"batch":[4.2943,0.27614,37.5,0.85505,0.42896,0.97703,0,0,100],"batch_ratios":[5.9695,5.4435,1.1126,4.2274,1.6076,4.3612,10.385,2.4648],"yes/no":[2.3939,0.091411,41.071,0.87538,0.6606,0.96982,12.5,10.714,70.536],"what":[0.55786,0.092641,36.458,0.89187,0.92275,0.63644,3.125,14.583,40.625],"where":[2.3948,0.078645,43.75,0.84389,0.50528,0.93353,6.25,0,78.125],"rest":[5.5295,0.072112,25,0.88338,0.2833,0.98411,6.25,0,93.75],"encoder_pairs":[0.09062,0.11327,0.10808,0.12011,0.3479,0.064433],"encoder_norm":[0.020467,0.00071102,0.0049531,0.0011936,0.02476,0.06694],"u_pairs":[0.012476,0.10718,0.075414,0.11086,0.35017,0.11677],"u_norm":[0.0058085,0.00021532,0.0015603,0.00035517,0.0088249,0.0218],"single_cancel":0.91972,"single_share":{"text_projection":[0.11136,0.11019,0.11239],"question_pool":[0.13027,0.014656,0.046402]},"single_counts":[158,20],"acc_cancel":0.69807,"acc_share":{"text_projection":[0.076045,0.097744,0.075495],"question_pool":[0.30589,0.051979,0.32091]},"acc_counts":[8,0]}}
{"v1_4":{"sha":"f5775c9d5362c9ccf5ba407cf33099ae96e8df383baacfc050a0464ed727bec1","commit":"ad633aaefefb8303fe44d63c27964a273731210b","closure":[5.37215676388314e-8,0.0000019713409074029187],"loss":0.7911,"encoder":[2.1126,0.070167,41.406,0.88636,0.65179,0.9549,13.281,11.719,63.281],"u":[1.6958,0.040337,46.094,0.8595,0.64602,0.88169,9.7656,11.328,57.031],"text_projection":[2.2009,0.091933,43.75,0.89033,0.63432,0.93576,13.672,12.109,62.109],"question_depthwise":[1.7047,0.053974,47.656,0.85881,0.71722,0.89748,15.234,10.547,58.594],"question_pointwise":[1.9299,0.064622,40.234,0.87241,0.62388,0.91128,10.156,11.328,58.594],"question_norm":[3.9039,0.43056,49.219,0.97957,0.97858,0.99992,34.375,13.672,69.922],"question_pool":[3.8997,0.40673,48.828,0.98137,0.98066,0.99992,34.375,13.672,69.922],"batch":[6.9567,0.1627,12.5,0.88121,0.37227,0.98755,0,0,87.5],"batch_ratios":[13.376,9.4119,0.7929,3.14,1.7326,8.8044,18.672,5.1091],"yes/no":[3.1654,0.15063,38.393,0.88692,0.65179,0.97871,17.857,10.714,70.536],"what":[0.36853,0.039292,42.708,0.89727,0.94743,0.589,4.1667,18.75,41.667],"where":[2.5398,0.00021343,50,0.82017,0.59738,0.94334,18.75,0,84.375],"rest":[7.8412,0.011935,37.5,0.88108,0.2202,0.99254,25,0,100],"encoder_pairs":[0.0021505,0.081426,0.10284,0.053005,0.25765,0.10227],"encoder_norm":[0.017369,0.00050702,0.0039647,0.00091611,0.020178,0.062546],"u_pairs":[-0.019173,0.073988,0.057517,0.057571,0.28359,0.064813],"u_norm":[0.0034743,0.00010927,0.001188,0.00027344,0.0068364,0.019563],"single_cancel":0.90506,"single_share":{"text_projection":[0.11291,0.10115,0.11312],"question_pool":[0.15325,0.019266,0.062296]},"single_counts":[162,34],"acc_cancel":0.58417,"acc_share":{"text_projection":[0.054803,0.12306,0.061213],"question_pool":[0.54574,0.036348,0.46943]},"acc_counts":[7,0]}}
{"v1_5":{"sha":"fe204f9a0db709a0aa4f8c423f97ee0001b7f4ef6a160e5e01a1ab6ff1bea93c","commit":"ad633aaefefb8303fe44d63c27964a273731210b","closure":[5.59228610086393e-8,0.0000016845774553075898],"loss":0.70635,"encoder":[2.1462,0.094869,39.844,0.88587,0.63784,0.95516,10.547,10.938,62.891],"u":[1.4189,0.077897,40.625,0.86923,0.66017,0.85769,6.25,10.156,56.641],"text_projection":[2.1089,0.085234,38.672,0.88869,0.69516,0.94456,12.891,10.547,62.109],"question_depthwise":[1.6604,0.080895,44.922,0.86835,0.73178,0.91218,14.062,8.5938,58.984],"question_pointwise":[1.8657,0.096942,39.453,0.87616,0.66041,0.90861,7.8125,9.375,58.984],"question_norm":[4.8577,0.55048,45.312,0.98713,0.99148,0.99995,31.641,12.891,71.875],"question_pool":[4.8862,0.60686,44.922,0.98727,0.98925,0.99996,31.641,12.891,71.875],"batch":[4.4655,0.1848,0,0.8805,0.70008,0.97767,0,0,62.5],"batch_ratios":[5.5942,18.265,0.91734,3.3368,0.66091,5.9953,16.168,0.6963],"yes/no":[2.7787,0.11785,41.071,0.89404,0.61072,0.98005,13.393,8.9286,72.321],"what":[0.48753,0.083364,38.542,0.89018,0.92719,0.55292,5.2083,18.75,41.667],"where":[2.97,0.090101,40.625,0.82763,0.57739,0.948,12.5,0,75],"rest":[5.6312,0.077649,37.5,0.87311,0.24092,0.9854,18.75,0,100],"encoder_pairs":[0.06053,0.08725,0.16465,0.046357,0.16402,-0.011076],"encoder_norm":[0.010358,0.00038548,0.0024618,0.00070234,0.016432,0.052479],"u_pairs":[0.043325,0.07723,0.11316,0.030265,0.19271,0.049809],"u_norm":[0.002197,0.00012412,0.00086543,0.00018849,0.0060402,0.01322],"single_cancel":0.90331,"single_share":{"text_projection":[0.11517,0.1107,0.1163],"question_pool":[0.1986,0.022472,0.071401]},"single_counts":[161,27],"acc_cancel":0.6638,"acc_share":{"text_projection":[0.064352,0.098724,0.063928],"question_pool":[0.21777,0.050502,0.19295]},"acc_counts":[5,0]}}
```

第五轮补充，依次为题数、Q5/11/17 居首的题数、最大一路占三路范数和中位数、Gate 强于 Q 比例、G/Q 各自范数中位数、G 与 Q 余弦低于 −0.5 的比例。
```json
{"d2_5": {"all": [256, [77, 72, 107], 0.71632, 0.83594, 0.052546, 0.020217, 0.066406], "yes/no": [112, [37, 33, 42], 0.70731, 0.85714, 0.0020827, 0.00064778, 0.10714], "where": [32, [14, 1, 17], 0.6583, 0.84375, 0.019062, 0.0059053, 0.0], "what": [96, [23, 37, 36], 0.73578, 0.8125, 0.1408, 0.048927, 0.03125]}, "e4b_5": {"all": [256, [123, 99, 34], 0.90108, 0.58594, 0.0085916, 0.020733, 0.15625], "yes/no": [112, [58, 43, 11], 0.94725, 0.58929, 0.00042571, 0.00064827, 0.23214], "where": [32, [8, 17, 7], 0.70857, 0.96875, 0.017922, 0.0040042, 0.0625], "what": [96, [56, 31, 9], 0.99141, 0.40625, 0.012265, 0.0481, 0.125]}, "v1_5": {"all": [256, [62, 111, 83], 0.84879, 0.62891, 0.010358, 0.016432, 0.10156], "yes/no": [112, [15, 57, 40], 0.87324, 0.72321, 0.00086673, 0.00065509, 0.16964], "where": [32, [22, 1, 9], 0.67801, 0.75, 0.028249, 0.0057846, 0.0625], "what": [96, [21, 53, 22], 0.96257, 0.41667, 0.026364, 0.052254, 0.052083]}}

```

## 2026-12-21 W3 首阶段快筛完成

`w3_v1_seed44_epoch5` 阶段一 V1 seed44/data42 epoch5 冻结分组写入，短答 Validation 子集96图673题。λ=0/0.25/0.5/1 准确率60.6241/61.0698/60.3269/59.5840%，三个配对区间均跨零。λ=1 动态偏移参与率秩中位数1.01475，仅4题超过1.1。全量待完成。
用户启动，提交348eae6，输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/w3_v1_seed44_epoch5/screen.json。6/8/6组零均值残差，原始V1当次与归档21题差异，采用当次λ0配对。逐图核验问题和donor，按图聚类bootstrap 5000次 seed42，按题计权，探索未多重校正。摘录汇总和位置偏移变化中位数如下。
```json
{"n":673,"images":96,"archive_mismatches":21,"scales":{"0.0":{"correct":408,"accuracy":60.62407132243685,"delta_pp":0,"ci95":[0,0],"gains":0,"losses":0,"geometry":{"rank":1,"cosine":1.000000000000001,"residual":0},"breakdown":{"how":11.11111111111111,"what":24.175824175824175,"where":76.92307692307693,"why":0,"yes/no":90.39039039039038},"free_form":31.470588235294116,"swap":{"n":673,"images":96,"archive_mismatch":21,"normal":{"accuracy":60.62407132243685,"delta_pp":0,"ci95":[0,0],"gains":0,"losses":0,"changed":0},"query":{"accuracy":59.73254086181278,"delta_pp":-0.8915304606240713,"ci95":[-2.3777056277056277,0.5356937955905222],"gains":5,"losses":11,"changed":60},"gate":{"accuracy":50.81723625557206,"delta_pp":-9.806835066864785,"ci95":[-12.972150339839123,-6.824830341150817],"gains":8,"losses":74,"changed":184},"both":{"accuracy":49.925705794947994,"delta_pp":-10.698365527488855,"ci95":[-13.910554239630367,-7.716049382716049],"gains":7,"losses":79,"changed":193}},"shift":{"query_shift_delta":0.037072233855724335,"gate_shift_delta":0.2817423939704895,"both_shift_delta":0.28023651242256165}},"0.25":{"correct":411,"accuracy":61.06983655274889,"delta_pp":0.44576523031203563,"ci95":[-0.17160591902408728,1.3254786450662739],"gains":4,"losses":1,"geometry":{"rank":1.0011515527594868,"cosine":0.9994176663706649,"residual":0.009946596765209027},"breakdown":{"how":0,"what":24.90842490842491,"where":76.92307692307693,"why":0,"yes/no":90.990990990991},"free_form":31.76470588235294,"swap":{"n":673,"images":96,"archive_mismatch":32,"normal":{"accuracy":61.06983655274889,"delta_pp":0,"ci95":[0,0],"gains":0,"losses":0,"changed":0},"query":{"accuracy":59.88112927191679,"delta_pp":-1.188707280832095,"ci95":[-2.651089607879234,0.15198146683136474],"gains":4,"losses":12,"changed":54},"gate":{"accuracy":51.114413075780085,"delta_pp":-9.955423476968797,"ci95":[-12.913144421954994,-7.230763983628923],"gains":6,"losses":73,"changed":184},"both":{"accuracy":50.074294205052006,"delta_pp":-10.99554234769688,"ci95":[-14.117743649183812,-8.119576314446146],"gains":5,"losses":79,"changed":193}},"shift":{"query_shift_delta":0.03707979619503021,"gate_shift_delta":0.28677162528038025,"both_shift_delta":0.28497186303138733}},"0.5":{"correct":406,"accuracy":60.326894502228825,"delta_pp":-0.2971768202080238,"ci95":[-1.5823468792178892,0.9077155824508321],"gains":6,"losses":8,"geometry":{"rank":1.0044496708360109,"cosine":0.9977784291594505,"residual":0.03863356906531569},"breakdown":{"how":11.11111111111111,"what":22.71062271062271,"where":78.84615384615384,"why":16.666666666666664,"yes/no":90.39039039039038},"free_form":30.88235294117647,"swap":{"n":673,"images":96,"archive_mismatch":47,"normal":{"accuracy":60.326894502228825,"delta_pp":0,"ci95":[0,0],"gains":0,"losses":0,"changed":0},"query":{"accuracy":59.286775631500745,"delta_pp":-1.040118870728083,"ci95":[-2.5835866261398177,0.43859649122807015],"gains":6,"losses":13,"changed":61},"gate":{"accuracy":51.114413075780085,"delta_pp":-9.212481426448738,"ci95":[-12.104732221407252,-6.461527165932453],"gains":6,"losses":68,"changed":191},"both":{"accuracy":50.81723625557206,"delta_pp":-9.50965824665676,"ci95":[-12.562219598583235,-6.666666666666667],"gains":7,"losses":71,"changed":192}},"shift":{"query_shift_delta":0.038041338324546814,"gate_shift_delta":0.3031708598136902,"both_shift_delta":0.2994908094406128}},"1.0":{"correct":401,"accuracy":59.58395245170877,"delta_pp":-1.040118870728083,"ci95":[-2.844964669419098,0.7962100894970485],"gains":12,"losses":19,"geometry":{"rank":1.014750108978834,"cosine":0.991059974851273,"residual":0.13848389568537042},"breakdown":{"how":0,"what":23.076923076923077,"where":76.92307692307693,"why":0,"yes/no":89.4894894894895},"free_form":30.294117647058822,"swap":{"n":673,"images":96,"archive_mismatch":87,"normal":{"accuracy":59.58395245170877,"delta_pp":0,"ci95":[0,0],"gains":0,"losses":0,"changed":0},"query":{"accuracy":59.43536404160476,"delta_pp":-0.1485884101040119,"ci95":[-1.3224910580221443,0.9750269236187148],"gains":5,"losses":6,"changed":47},"gate":{"accuracy":51.114413075780085,"delta_pp":-8.469539375928678,"ci95":[-11.442187996910636,-5.674745861229201],"gains":7,"losses":64,"changed":180},"both":{"accuracy":50.52005943536404,"delta_pp":-9.063893016344725,"ci95":[-12.217278863855526,-6.125340114550116],"gains":8,"losses":69,"changed":196}},"shift":{"query_shift_delta":0.03903797268867493,"gate_shift_delta":0.3355461359024048,"both_shift_delta":0.3413836658000946}}}}
```
补充各λ依次列正常/换Query/换Gate/全换正确数，三种交换效应相对λ0的差值及95%区间pp，秩P25/50/75/90，秩>1.1题数，判断/what/where净增加正确数，正误翻转涉及图数。
```json
[[[408, 402, 342, 336], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [1.0, 1.0, 1.0, 1.0], 0, [0, 0, 0], 0], [[411, 403, 344, 337], [[-0.2972, -1.6794, 1.0402], [-0.1486, -1.1494, 0.774], [-0.2972, -1.2821, 0.59]], [1.00001, 1.00115, 1.00245, 1.00331], 0, [2, 2, 0], 4], [[406, 399, 344, 342], [[-0.1486, -1.7964, 1.4902], [0.5944, -0.7634, 1.9727], [1.1887, -0.1429, 2.504]], [1.00002, 1.00445, 1.00964, 1.013], 0, [0, -4, 1], 12], [[401, 400, 344, 340], [[0.7429, -0.4386, 1.9639], [1.3373, -0.5747, 3.1915], [1.6345, -0.1529, 3.4483]], [1.00007, 1.01475, 1.0353, 1.04875], 4, [-3, -3, 0], 22]]

```

## 2026-12-21 W3 完整验证完成

PathVQA `w3_v1_seed44_epoch5`，阶段一 V1 seed44/data42 epoch5 冻结干预，带短答指令 Validation 6259题，λ=0/0.25/0.5/1 Overall 60.0895/60.1534/60.0256/59.2427%。相对当次 λ0 净 +4/−4/−53 题。0.25 在快筛外5586题仅多对1题，1.0显著下降。未验证重新训练。

[W3_DONE] /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/w3_v1_seed44_epoch5，exit_code=0。冻结原始输出叠加 6/8/6 层分组零均值残差，λ=0.5 主对照，其余探索。固定贪心 raw 32 tokens。核对权重、配置、归档、F1绑定哈希及832图四组逐题判分。λ0与训练归档239条不同，保留归档；stable 剔除这些题。以下为 summary.json 及绑定。rank 为加到P20前动态偏移矩阵的未中心化参与率秩，residual 为位置残差能量占比。
```json
[{"n":6259,"images":832,"archive_mismatches":239,"scales":{"0.0":{"correct":3761,"accuracy":60.0894711615274,"delta_pp":0,"ci95":[0,0],"gains":0,"losses":0,"geometry":{"rank":1,"cosine":1.000000000000001,"residual":0},"breakdown":{"how":8.527131782945736,"other":7.142857142857142,"what":23.626373626373624,"when":0,"where":74.57212713936431,"why":0,"yes/no":90.944},"free_form":29.323548181238035},"0.25":{"correct":3765,"accuracy":60.15337913404697,"delta_pp":0.06390797251957181,"ci95":[-0.24088839701184697,0.3650810116577752],"gains":44,"losses":40,"geometry":{"rank":1.0013027592446433,"cosine":0.9993508526500583,"residual":0.009696413180396626},"breakdown":{"how":8.527131782945736,"other":7.142857142857142,"what":23.97959183673469,"when":0,"where":74.57212713936431,"why":0,"yes/no":90.78399999999999},"free_form":29.610721123165284},"0.5":{"correct":3757,"accuracy":60.025563189007826,"delta_pp":-0.06390797251957181,"ci95":[-0.41935652992938505,0.29954989341990257],"gains":53,"losses":57,"geometry":{"rank":1.0049967450351438,"cosine":0.9975145664262518,"residual":0.037689299425344},"breakdown":{"how":8.527131782945736,"other":7.142857142857142,"what":23.587127158555727,"when":0,"where":74.57212713936431,"why":4.761904761904762,"yes/no":90.816},"free_form":29.323548181238035},"1.0":{"correct":3708,"accuracy":59.24269052564307,"delta_pp":-0.8467806358843265,"ci95":[-1.332434883045454,-0.36682323198418126],"gains":80,"losses":133,"geometry":{"rank":1.0171117622343284,"cosine":0.9903504522350622,"residual":0.13544294875081314},"breakdown":{"how":7.751937984496124,"other":7.142857142857142,"what":22.605965463108323,"when":0,"where":71.39364303178483,"why":0,"yes/no":90.52799999999999},"free_form":28.047223994894704}}},{"run":{"checkpoint":"pathvqa/outputs/阶段一/pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629/checkpoints/epoch_5","model":"/root/autodl-tmp/model","method":"visual_selection_prefix_p20_v1","weights":"fe204f9a0db709a0aa4f8c423f97ee0001b7f4ef6a160e5e01a1ab6ff1bea93c","config":"20df491bea68164b6bdab01c503f8b926e82cc9743365f22efdcbd784f6c87f2","archive":"128ad1b987ddb5f76a12e657d5b4099a428af070ceffec6b70f499e037de53e5","comparisons":"pathvqa/outputs/阶段一/pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629/eval_validation/epoch_5/pathvqa_comparisons.json","commit":"cc21d752301c487efd4e8d625d5e047b27dc383f"},"source":"c999cff63bacce8192a7235b1939ef5c6e5fed2dfd97640ab98db0bae01dfd60","scales":[0,0.25,0.5,1],"commit":"348eae69d8059c0961e236ece3684f727661b4ac"}]
```
分组按题计权，图像聚类 bootstrap 5000 次 seed42，百分位95%区间，未校正多重比较。依次题数、四档正确数、后三档各自相对λ0改对/改错/差值pp/区间下上限。remaining 为快筛外，present 为 What is present?，rest 剔除该模板和 Where is this?；rank1 为 λ1 秩 P25/50/75/90/99/最大值及超过1.1的题数。
```json
{"all": [6259, [3761, 3765, 3757, 3708], [44, 40, 0.0639, -0.2409, 0.3651], [53, 57, -0.0639, -0.4194, 0.2995], [80, 133, -0.8468, -1.3324, -0.3668]], "remaining": [5586, [3353, 3354, 3351, 3307], [40, 39, 0.0179, -0.3022, 0.3471], [47, 49, -0.0358, -0.4157, 0.3473], [68, 114, -0.8235, -1.3406, -0.3302]], "stable": [6020, [3734, 3735, 3728, 3681], [31, 30, 0.0166, -0.2558, 0.3049], [41, 47, -0.0997, -0.4255, 0.2359], [68, 121, -0.8804, -1.3468, -0.4055]], "yn": [3125, [2842, 2837, 2838, 2829], [10, 15, -0.16, -0.4779, 0.1567], [15, 19, -0.128, -0.496, 0.2286], [21, 34, -0.416, -0.8954, 0.0319]], "what": [2548, [602, 611, 601, 576], [31, 22, 0.3532, -0.2354, 0.9762], [32, 33, -0.0392, -0.7761, 0.7012], [54, 80, -1.0204, -2.0522, -0.0752]], "where": [409, [305, 305, 305, 292], [2, 2, 0.0, -0.978, 0.978], [4, 4, 0.0, -1.4634, 1.2255], [4, 17, -3.1785, -5.3922, -0.9804]], "present": [1331, [470, 480, 471, 451], [29, 19, 0.7513, -0.3051, 1.8651], [29, 28, 0.0751, -1.2327, 1.394], [49, 68, -1.4275, -3.2695, 0.4422]], "rest": [4696, [3108, 3103, 3103, 3080], [15, 20, -0.1065, -0.3451, 0.1295], [22, 27, -0.1065, -0.3811, 0.1705], [29, 57, -0.5963, -0.9692, -0.2366]], "rank1": [[1.00007, 1.01711, 1.03509, 1.04781, 1.10444, 1.23267], 69]}

```

## 2026-12-21 W3 分组写入独立重训

PathVQA pathvqa_v1_w3_answer90_stop10_lr3e4_5ep_seed44，6f892c7，seed44/data42，阶段一 V1 加 6/8/6 分组零均值写入残差 λ=0.5，新增参数0。答案90/10，读写3e-4，batch2累积16，epoch5，Validation raw greedy 32，6259题832图，exit_code=0。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/20261221_115122_7160/w3/ 下 eval_validation 和 eval_validation_no_instruction 的 epoch_5。基线同阶段 pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629，同协议逐题核对ID、图、问题、题型、参考答案。按图配对 bootstrap 5000次 seed42，题加权，95%百分位差值区间，未校正多重比较。

协议 | V1→W3 Overall % | 改对/改错 | 差值pp [95% CI] | W3 YN/Free % | W3 how/other/what/when/where/why %
---|---|---|---|---|---
短答 | 59.9936→60.6966 | 269/225 | +0.7030 [0.0159,1.4076] | 92.3840/29.1002 | 9.3023/7.1429/23.2339/0/74.8166/4.7619
无指令 | 60.9203→61.1599 | 237/222 | +0.2397 [-0.4270,0.9084] | 93.0240/29.3874 | 7.7519/7.1429/23.5086/7.6923/75.5501/4.7619

短答/无指令分别按参考 yes(1712)、no(1413)、Free(3134) 正确数变化为 -15/+59/0 和 +15/-1/+1。训练诊断按 epoch 分箱均值（31/31/31/30/31 次），动态偏移参与率秩 1.011505/1.017419/1.019197/1.020094/1.022480，残差能量占比 0.012256/0.024892/0.029045/0.029970/0.029463。末轮5/11/17层平均门控 0.107940/0.314443/0.577617。单种子，收益集中在判断题且方向依赖提示词。

## 2026-12-21 G1 门控回传梯度缩放独立重训

PathVQA pathvqa_v1_g1_answer90_stop10_lr3e4_5ep_seed44，6f892c7，seed44/data42，阶段一 V1 仅 Gate→问题摘要梯度乘0.25，答案90/10，读写3e-4，batch2累积16，epoch5 Validation raw greedy 32，6259题832图，20:53:28 +08:00 exit_code=0。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/20261221_115122_7160/g1/ 下 eval_validation 和 eval_validation_no_instruction 的 epoch_5。与上条 W3 及其阶段一 V1 基线逐题核对 ID、图、题目、参考、题型。按图配对 bootstrap 5000次 seed42，题加权，95%百分位差值区间，未校正多重比较。

协议 | Overall/YN/Free % | how/other/what/when/where/why % | 相对V1改对/改错，差值pp [95% CI] | 相对W3差值pp [95% CI]
---|---|---|---|---
短答 | 59.6900/91.2320/28.2387 | 6.2016/7.1429/22.8807/0/71.6381/0 | 237/256，-0.3036 [-1.0096,0.3992] | -1.0066 [-1.7629,-0.2520]
无指令 | 60.2013/92.0960/28.3982 | 9.3023/7.1429/22.6060/0/73.5941/0 | 202/247，-0.7190 [-1.3688,-0.0647] | -0.9586 [-1.6483,-0.2531]

相对V1短答/无指令 yes、no、Free 净变化 -25/+33/-27 和 -8/-7/-30，其中 what -12/-21，where -11/-9。末轮各31次诊断均值 V1→G1，question_context_grad_norm 0.058319→0.013917，maps_grad_norm 0.148346→0.224511，5/11/17层权重 0.286465/0.459172/0.254363→0.182508/0.538731/0.278761，归一化熵 0.842141/0.882213/0.809417→0.583065/0.664483/0.543957。梯度范数与注意力集中程度均无法单独证明定位质量或更新幅度。

## 2026-12-22 G2 Gate 独立池化重训

PathVQA pathvqa_v1_g2_answer90_stop10_lr3e4_5ep_seed44，6f892c7，seed44/data42，阶段一 V1 复制 question_pool 初始化独立 gate_pool（+128参数），共享文本投影、卷积及归一化。答案90/10，读写3e-4，batch2累积16，epoch5 Validation raw greedy 32，6259题832图。G2及套件 01:17:48 +08:00 exit_code=0，shutdown_exit_code=0。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/20261221_115122_7160/g2/ 下 eval_validation 和 eval_validation_no_instruction 的 epoch_5。与上两条 W3/G1 及其阶段一 V1 基线逐题核对 ID、图、题目、参考、题型。按图配对 bootstrap 5000次 seed42，题加权，95%百分位差值区间，未校正多重比较。

协议 | Overall/YN/Free % | how/other/what/when/where/why % | 相对V1改对/改错，差值pp [95% CI] | 相对W3差值pp [95% CI] | 相对G1差值pp [95% CI]
---|---|---|---|---|---
短答 | 59.5303/91.7120/27.4410 | 6.9767/14.2857/21.5463/0/73.3496/0 | 234/263，-0.4633 [-1.1367,0.2494] | -1.1663 [-1.8938,-0.4346] | -0.1598 [-0.8662,0.5602]
无指令 | 60.5848/92.1920/29.0683 | 9.3023/7.1429/22.8022/0/77.5061/0 | 184/205，-0.3355 [-0.9748,0.3287] | -0.5752 [-1.2624,0.1455] | +0.3834 [-0.2960,1.1091]

相对V1短答/无指令 yes、no、Free 净变化 -46/+69/-52 和 -9/-3/-9，其中 what -46/-16，where -4/+7。短答 Free 差 -1.6592pp [-2.7822,-0.5329]，无指令 where 差 +1.7115pp [-0.9804,4.4010]。
训练诊断每轮31/31/31/30/31次采样，gate_pool_summary_cos 均值 0.9999248/0.9998674/0.9999341/0.9999641/0.9999748。CPU 读 epoch3/4/5 权重，question_pool 与 gate_pool 余弦 0.997063/0.996942/0.996603，差值 L2 0.062585/0.062372/0.064241。末轮 question_context_grad_norm 0.0539212，maps_grad_norm 0.1529886，5/11/17层权重 0.2059362/0.5326010/0.2614628，归一化熵 0.5646651/0.7824511/0.6515877。参数出现差异，训练摘要方向仍高度相似。

## 2026-12-22 W3_retrained_sweep/20261222_093614_1516

PathVQA Validation，170fd62，固定 pathvqa_v1_w3_answer90_stop10_lr3e4_5ep_seed44（data42，epoch5，训练λ=0.5，6/8/6），仅改变推理残差系数。raw greedy 32，6259题832图，09:36:14–11:39:25 +08:00，exit_code=0。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/W3_retrained_sweep/20261222_093614_1516/lambda_<λ>/{eval_validation,eval_validation_no_instruction}/。权重 SHA256 a5cc0eaac5fa6a63bc41f698ee43416a61f36ce04ce92285bc3b437c7b8fca81。两协议0.5的 comparisons 均与原 WG/20261221_115122_7160/w3 对应归档完全一致。逐题核对 ID/图像/问题/参考/题型，相对同协议0.5按图配对 bootstrap 5000次 seed42，题加权，95%百分位区间，未校正多重比较。主比较0对0.5。

协议 λ | 正确数 | Overall/YN/Free % | how/other/what/when/where/why % | 预测变化/改对/改错 | 差值95%CI pp
---|---|---|---|---|---
短答 0 | 3803 | 60.7605/92.288/29.3235 | 9.3023/7.1429/23.7049/0/73.5941/4.7619 | 429/49/45 | [-0.2347,0.3811]
短答 0.25 | 3813 | 60.9203/92.352/29.5788 | 9.3023/7.1429/23.9011/0/74.3276/4.7619 | 278/38/24 | [-0.0468,0.4988]
短答 0.5 | 3799 | 60.6966/92.384/29.1002 | 9.3023/7.1429/23.2339/0/74.8166/4.7619 | 0/0/0 | [0,0]
短答 0.75 | 3794 | 60.6167/92.384/28.9407 | 9.3023/7.1429/23.1947/0/73.8386/4.7619 | 275/24/29 | [-0.3106,0.1571]
短答 1 | 3784 | 60.4569/92.48/28.5258 | 9.3023/7.1429/22.7237/0/73.5941/4.7619 | 481/48/63 | [-0.5918,0.1130]
无指令 0 | 3826 | 61.128/93.024/29.3235 | 6.9767/7.1429/23.3124/7.6923/76.5281/4.7619 | 442/42/44 | [-0.2891,0.2231]
无指令 0.25 | 3826 | 61.128/92.8/29.5469 | 7.7519/7.1429/23.7049/7.6923/75.5501/4.7619 | 294/24/26 | [-0.2769,0.2151]
无指令 0.5 | 3828 | 61.1599/93.024/29.3874 | 7.7519/7.1429/23.5086/7.6923/75.5501/4.7619 | 0/0/0 | [0,0]
无指令 0.75 | 3827 | 61.144/93.12/29.2597 | 8.5271/7.1429/23.3516/7.6923/75.3056/4.7619 | 294/28/29 | [-0.2734,0.2499]
无指令 1 | 3830 | 61.1919/93.184/29.2916 | 7.7519/7.1429/23.2339/7.6923/76.5281/4.7619 | 470/52/50 | [-0.3018,0.3606]

## 2026-12-22 w3_grad_seed44_epoch5_train256

027b586，exit_code=0，98.0s 采样，PathVQA Train 固定 WG/20261221_115122_7160/w3 seed44 data42 epoch5（权重 a5cc0eaac5fa6a63bc41f698ee43416a61f36ce04ce92285bc3b437c7b8fca81）。沿用 question_grad_seed44_train256_strict/sample.json（df58391f52276dec4307abf09dab7240e24b20dc659b6021af3320f4494fadea），256图各1题，8组各32，逐题90/10损失，eval 模式，不更新权重。Overall 不适用。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/w3_grad_seed44_epoch5_train256/{results.json,run.log,status.txt}。训练损失均值共享/分组 0.718041/0.710845，yes/no 112题 0.052796/0.049026，what 96题 1.498813/1.485000，where 32题 0.238766/0.226500，其他16题 1.648675/1.667346。条件块解析导数与修正和的最大归一化误差 2.60e-7。

A/B/C/D 分别为（前向λ，写入局部反向λ）=(0,0)/(0,0.5)/(0.5,0)/(0.5,0.5)。B、C 为诊断用替代梯度。先按32题累积原始梯度再取8组中位数，AB/AC/CD/AD/BD 表示顺序比较，差值范数除以前者范数。仅动态写入链路，未含优化器、裁剪、P20直连及视觉提示参数。
模块 | 相对差 AB/AC/CD/AD/BD | 余弦 AB/AC/CD/AD/BD | D/C 范数比
---|---|---|---
write | .18569/.41650/.18718/.46368/.41905 | .98355/.91323/.98405/.89715/.91221 | 1.03606
gate | .17810/.71564/.19659/.64277/.72371 | .99480/.69337/.99092/.76937/.68563 | 1.05705
encoder | .13254/.47628/.15763/.40332/.44788 | .99749/.88767/.99041/.91586/.89647 | 1.06776
query | .16313/.35672/.18378/.30962/.35610 | .99490/.94179/.99548/.95095/.94379 | 1.10631
key | .13515/.32780/.16753/.31673/.35868 | .99585/.95122/.99470/.95657/.94847 | 1.11842
value | .15318/.46377/.14632/.46378/.44404 | .99295/.88865/.99182/.89207/.89683 | 1.08232

六模块各8/8组 AC>AB。与D方向比较，C比B更近的组数各8/8，Gate为7/8。5/11/17层动态分量 D/C 范数比1.02516/0.95909/1.06232，门控后条件块 D/C 比1.08514/0.95923/1.09021，11层8组均下降，17层8组均上升。固定终点权重局部观测，无法据此归因训练收益。

## 2026-12-22 W3-F 单组重训

PathVQA pathvqa_v1_w3f_answer90_stop10_lr3e4_5ep_seed44，1d7455b，seed44/data42，W3 6/8/6 λ=0.5，仅截断分组残差反向，checkpoint detach_residual=true。共享初始化审计与 W3 一致。答案90/10，读写3e-4，batch2累积16，epoch5 Validation raw greedy 32，6259题832图，13:26:16–17:33:17 +08:00，exit_code=0。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/20261222_132616_9032/w3f/ 下 eval_validation 和 eval_validation_no_instruction 的 epoch_5。对照同阶段 pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629 和 WG/20261221_115122_7160/w3。两协议逐题核对 ID、图、题目、参考、题型。按图配对 bootstrap 5000次 seed42，题加权，95%百分位差值区间，未校正多重比较。

协议 | Overall/YN/Free % | how/other/what/when/where/why % | 相对V1改对/改错，差值pp [95% CI] | 相对W3改对/改错，差值pp [95% CI]
---|---|---|---|---
短答 | 58.9711/92.0000/26.0370 | 8.5271/0/21.0754/0/65.5257/0 | 274/338，-1.0225 [-1.8041,-0.2634] | 246/354，-1.7255 [-2.5091,-0.9555]
无指令 | 61.1120/92.9600/29.3555 | 9.3023/7.1429/23.4301/0/75.7946/0 | 229/217，+0.1917 [-0.5372,0.9123] | 221/224，-0.0479 [-0.7224,0.6501]

无指令减短答的差值 W3-F 相对 W3 增加 1.6776pp [0.9693,2.4201]。短答较W3少对108题，YN -12、Free -96（what -55、where -38）。探索性按参考答案分组，短答 W3→W3-F oral 111→39/117、liver 56→13/85、其他开放题745→764/2932。无指令对应111→112、43→59、767→749。W3-F 短答 what oral 0/56，无指令52/56。短答 liver 中50次输出 hepatobiliary。
训练诊断每轮31/31/31/30/31次采样。末轮5/11/17层平均门控0.56956/0.16045/0.26999，归一化熵0.79676/0.72321/0.77363，动态秩1.01948，残差能量占比0.02699，question_context_grad_norm 0.04027，maps_grad_norm 0.15377。仅单种子，门控变化与特定答案失分间因果关系未验证。

## 2026-12-23 epoch_check/20261223_102052_1964，V1-90 和 W3 补评
PathVQA Validation，seed44/data42，90/10，读写 LR 3e-4，五轮训练固定权重，短答 raw greedy 32。补评 epoch3/4，复用各自 epoch5。路径 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/epoch_check/20261223_102052_1964/{v1,w3}/epoch_{3,4}/。原运行分别为 pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629 和 WG/20261221_115122_7160/w3。exit_code=0，25036次 status=ok。六组均在第430题前出现 PIL Truncated File Read 警告。逐题核对6259题832图、参考、题型、checkpoint 路径，predictions 重新归一化精确匹配与 comparisons 全部一致。

模型轮次 | Overall/YN/Free % | how/other/what/when/where/why %
---|---|---
V1-90 3 | 57.1018/88.832/25.4627 | 6.9767/7.1429/20.2512/0/66.2592/4.7619
V1-90 4 | 59.0510/90.336/27.8558 | 8.5271/7.1429/22.3312/0/71.1491/4.7619
V1-90 5 | 59.9936/90.976/29.1002 | 8.5271/7.1429/23.3516/0/74.3276/4.7619
W3 3 | 59.3386/91.328/27.4410 | 7.7519/7.1429/22.3312/0/68.4597/0
W3 4 | 60.0575/92.128/28.0791 | 7.7519/7.1429/22.6845/0/70.9046/4.7619
W3 5 | 60.6966/92.384/29.1002 | 9.3023/7.1429/23.2339/0/74.8166/4.7619

按图配对 bootstrap 5000次 seed42，题加权，95%百分位区间，未校正多重比较。W3减V1-90第3/4/5轮 +2.2368/+1.0066/+0.7030pp，开放题净+62/+7/0。第5轮相对第3轮优势缩小1.5338pp，变化区间[-2.3739,-0.6633]。4→5轮 V1-90 +0.9426 [0.4071,1.4754]，W3 +0.6391 [0.1166,1.1649]。

## 2026-12-23 返修第一批 1/5 V1-90 seed45

PathVQA pathvqa_v1_answer90_stop10_lr3e4_5ep_seed45，7ed7965，模型45/data42，原版 V1 逐题答案均值90%+停止10%，相对阶段一 seed44 仅换模型种子，读写3e-4，batch2累积16，保存3/4/5，固定 epoch5 Validation，raw greedy 32，6259题832图。14:20:54 +08:00 exit_code=0。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/20261223_111249_3868/v1_90_seed45/ 下 eval_validation 和 eval_validation_no_instruction 的 epoch_5。

协议 | 正确数 | Overall/YN/Free % | how/other/what/when/where/why %
---|---|---|---
短答 | 3767 | 60.1853/92.0000/28.4620 | 10.0775/14.2857/22.2135/0/75.7946/4.7619
无指令 | 3804 | 60.7765/92.2560/29.3874 | 10.8527/7.1429/23.2732/0/76.2836/4.7619

短答较投稿版同 seed45 的59.2427%高0.9426pp，净+59题。与阶段一V1-90 seed44核对题目、图像、参考和题型，短答/无指令分别净+12/-9题，判断+32/-10，开放-20/+1。末轮31次诊断平均门控5/11/17层0.48973/0.28825/0.22203，归一化熵0.85466/0.65610/0.73875。

## 2026-12-23 返修第一批 2/5 W3-90 seed45、3/5 V1-90 seed46

PathVQA Validation，7ed7965，data42，90/10监督，读写3e-4，batch2累积16，5轮保存3/4/5，epoch5短答及无指令 raw greedy 32，6259题832图。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/20261223_111249_3868/ 下各自子目录的 eval_validation 和 eval_validation_no_instruction 的 epoch_5。
- pathvqa_v1_w3_answer90_stop10_lr3e4_5ep_seed45，w3_90_seed45/，17:30:56 exit_code=0。同种子增加6/8/6分组残差λ0.5。末轮31次门控均值5/11/17层0.78520/0.09560/0.11919，地图熵0.74685/0.56347/0.69329，动态秩1.01124，残差能量0.02903。
- pathvqa_v1_answer90_stop10_lr3e4_5ep_seed46，v1_90_seed46/，20:47:08 exit_code=0。仅更换模型种子。末轮31次门控均值0.07708/0.45860/0.46432，熵0.74643/0.79754/0.70157。

模型及协议 | 正确数 | Overall/YN/Free % | how/other/what/when/where/why %
---|---|---|---
W3-45 短答 | 3708 | 59.2427/91.456/27.1219 | 9.3023/7.1429/22.2527/0/66.0147/0
W3-45 无指令 | 3808 | 60.8404/92.064/29.7064 | 10.0775/7.1429/23.6656/7.6923/76.2836/4.7619
V1-46 短答 | 3716 | 59.3705/92.224/26.6114 | 10.8527/7.1429/21.5463/0/65.7702/4.7619
V1-46 无指令 | 3804 | 60.7765/92.448/29.1959 | 13.1783/7.1429/22.6060/0/78.2396/4.7619

seed45 W3减V1-90，逐题对齐，图像配对bootstrap 5000次seed42，题加权。短答改对223改错282，−0.9426pp，95%区间[-1.7112,-0.2385]。无指令改对230改错226，+0.0639pp，区间[-0.6299,0.7951]。

## 2026-12-24 W3-90 seed46 和 W3 seed44 问题通路消融（09:11）
根目录 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/。各子目录下 eval_validation/epoch_5，另列无指令为 eval_validation_no_instruction/epoch_5。PathVQA Validation 6259题，data42，W3 6/8/6 λ=0.5，90/10，读写3e-4，batch2累积16，第5轮 raw greedy32。以下三组单组 exit_code=0。

实验及相对目录 | Overall/YN/Free | how/other/what/when/where/why
---|---|---
pathvqa_v1_w3_answer90_stop10_lr3e4_5ep_seed46 20261223_111249_3868/w3_90_seed46 短答 | 58.8433/91.2/26.5795 | 9.3023/7.1429/22.2135/0/61.8582/4.7619
同组无指令 | 60.6646/92.416/29.0045 | 11.6279/7.1429/23.0377/0/74.5721/4.7619
pathvqa_w3_c_qmap_answer90_stop10_lr3e4_5ep_seed44 after_20261223_111249_3868_seed44/c_qmap | 59.738/91.392/28.1749 | 10.0775/7.1429/22.606/0/71.3936/4.7619
pathvqa_w3_c_gate_answer90_stop10_lr3e4_5ep_seed44 after_20261223_111249_3868_seed44/c_gate | 58.7634/91.04/26.5795 | 7.7519/14.2857/21.7033/0/65.5257/0

seed46 与 V1-90 同 seed 比，短答 −0.5272pp，无指令 −0.1119pp。第五组取消，旧队列整体退出1。005a16b 消融预检确认 C-qmap 共享查询、门控梯度为正，C-gate 共享层 logits、问题到门控断开。原生嵌入未变。完整 20261221_115122_7160/w3 减同 seed44 消融，按题号、图和题型对齐，按图配对 bootstrap 5000次 seed42，题加权95%百分位区间，未校正。Overall 832图，Where 409题408图。对 C-qmap 改对293改错233，+0.9586pp [0.2248,1.6667]，Where 35/21，+3.4230pp [−0.2445,7.0732]。对 C-gate 312/191，+1.9332pp [1.1876,2.6865]，Where 53/15，+9.2909pp [5.5958,13.2353]。Image-only 验证中。

### 2026-12-24 09:19:05 Image-only 短答完成
pathvqa_w3_c_image_only_answer90_stop10_lr3e4_5ep_seed44，005a16b，PathVQA Validation 6259 题，seed44/data42，W3 6/8/6 λ=0.5，90/10，读写 3e-4，batch2 累积16，第5轮短答 raw greedy32。提示分支移除问题编码器，Query 与层 logits 跨问题共享，预检原生嵌入不变，同图换问题偏移最大差0。Overall/YN/Free 59.0350/90.7840/27.3772%，how/other/what/when/where/why 8.5271/14.2857/21.9780/0/69.6822/0%。整批 exit_code=0。输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/after_20261223_111249_3868_seed44/c_image_only/eval_validation/epoch_5/。

## 2026-12-24 09:52 W3 seed44 无额外指令复评前两组
PathVQA Validation，005a16b，seed44/data42，W3 6/8/6 λ=0.5，90/10，读写3e-4，复用epoch5，raw greedy32 --no-instruction。路径 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/after_20261223_111249_3868_seed44/<模式>/eval_validation_no_instruction/epoch_5/。各6259题。对照 WG/20261221_115122_7160/w3/eval_validation_no_instruction/epoch_5/。按题号、图、题型、问题和参考逐题配对，完整减消融，图像bootstrap 5000次seed42，题加权95%百分位区间，未校正。Overall 832图，Where 409题408图。
- pathvqa_w3_c_qmap_answer90_stop10_lr3e4_5ep_seed44，c_qmap，共享 Query，09:31:46 完成。Overall/YN/Free 60.7925/92.448/29.2278，how/other/what/when/where/why 9.3023/7.1429/23.1554/0/76.2836/4.7619。完整改对222改错199，+0.3675pp [-0.2756,1.0336]。Where 17/20，−0.7335pp [-3.6675,2.2059]。
- pathvqa_w3_c_gate_answer90_stop10_lr3e4_5ep_seed44，c_gate，共享层 logits，09:44:12 完成。Overall/YN/Free 59.9137/91.52/28.3982，how/other/what/when/where/why 9.3023/14.2857/22.5275/0/73.5941/4.7619。完整改对278改错200，+1.2462pp [0.4996,2.0147]。Where 30/22，+1.9560pp [-1.4706,5.3922]。

## 2026-12-24 09:56:06 W3 无指令复评完成，exit_code=0
pathvqa_w3_c_image_only_answer90_stop10_lr3e4_5ep_seed44，005a16b，PathVQA Validation，seed44/data42，W3 6/8/6 λ=0.5，90/10，读写3e-4，epoch5 raw greedy32 --no-instruction，提示分支移除问题编码器，共享 Query 及层 logits。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/after_20261223_111249_3868_seed44/c_image_only/eval_validation_no_instruction/epoch_5/。Overall/YN/Free 60.8084/92.16/29.5469，how/other/what/when/where/why 10.8527/7.1429/23.5871/0/75.5501/4.7619。
沿用前两组逐题核对及图像配对 bootstrap 方法。6259题832图，较 Image-only，C-gate 改对214改错270，−0.8947pp [-1.6420,-0.1413]，C-qmap 205/206，−0.0160pp [-0.6790,0.6559]，W3 250/228，+0.3515pp [-0.3977,1.0778]。交互项 W3−C-qmap−C-gate+Image-only 为 +1.2622pp [0.2903,2.2082]。Where 409题408图，同序差值 −1.9560、+0.7335、0（26/26），交互 +1.2225pp [-3.4146,5.6373]。单 seed 探索性结果。

## 2026-12-24 13:35:27 A1 词级读取完成
pathvqa_w3_a1_answer90_stop10_lr3e4_5ep_seed44，475cd35，PathVQA seed44/data42，W3 6/8/6 λ=0.5，Gate 保持原文本摘要，每词独立空间 softmax 后按文本池化权重融合，1,864,963 参数。90/10，读写3e-4，batch2累积16，第5轮无额外指令 Validation raw greedy32。exit_code=0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/token_reading_20261224_103011_45330/a1/eval_validation_no_instruction/epoch_5/。Overall/YN/Free 60.8723/92.608/29.2278，how/other/what/when/where/why 10.0775/7.1429/22.9984/0/77.0171/4.7619。
同协议逐题核验题号、图、题型、问题、参考。按图配对bootstrap 5000次seed42，题加权95%百分位区间，未校正。6259题，A1减 W3 改对192改错210，−0.2876pp [-0.9918,0.4001]；减 C-qmap 227/222，+0.0799pp [-0.6760,0.8449]；减 Image-only 237/233，+0.0639pp [-0.7143,0.8539]。Where 409题同序24/18 +1.4670pp [-1.7073,4.6455]，21/18 +0.7335pp [-2.2059,3.6814]，32/26 +1.4670pp [-1.9608,5.1471]。较 W3 What 和 Yes/No 各净少13题。

## 2026-12-24 16:38:31 A2 视觉引导词级读取完成
pathvqa_w3_a2_answer90_stop10_lr3e4_5ep_seed44，475cd35，PathVQA seed44/data42，W3 6/8/6 λ=0.5，A1 词权重加入视觉匹配 log-mean-exp，温度1，原 Gate，1,864,966 参数。90/10，读写3e-4，batch2累积16，第5轮无额外指令 Validation raw greedy32。A2 和队列 exit_code=0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/token_reading_20261224_103011_45330/a2/eval_validation_no_instruction/epoch_5/。Overall/YN/Free 60.4090/92.2560/28.6535，how/other/what/when/where/why 9.3023/7.1429/22.2527/7.6923/77.2616/4.7619。5/11/17层 gamma 从1到1.000011/0.998339/1.008177。
同协议逐题核验题号、图、题型、问题、参考。按图配对bootstrap 5000次seed42，题加权95%百分位区间，未校正。6259题，A2减 W3 改对192改错239，−0.7509pp [-1.4481,-0.0322]；减 C-qmap 203/227，−0.3834pp [-1.0868,0.3267]；减 Image-only 212/237，−0.3994pp [-1.1106,0.3346]；减 A1 218/247，−0.4633pp [-1.1983,0.2974]。Where 409题同序20/13 +1.7115pp [-0.9804,4.4118]，21/17 +0.9780pp [-1.9608,3.9120]，24/17 +1.7115pp [-1.2255,4.8900]，23/22 +0.2445pp [-2.9412,3.4230]。较 W3 What 净少32题、Yes/No 少24题。

## 2026-12-24 19:52:27 E 通用与差异摘要读取完成
pathvqa_w3_e_answer90_stop10_lr3e4_5ep_seed44，5533f87，PathVQA seed44/data42，W3 6/8/6 λ=0.5，每层增加共享参考 Query，原 LN 通用摘要加 0.25 倍无仿射 LN 差异摘要，共用 Value 投影，1,865,347 参数。90/10，读写3e-4，batch2累积16，第5轮无额外指令 Validation raw greedy32。exit_code=0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/spatial_reading_20261224_164852_55778/e/eval_validation_no_instruction/epoch_5/。Overall/YN/Free 60.3930/92.1920/28.6854，how/other/what/when/where/why 10.8527/0/22.7237/0/74.5721/4.7619。首批参考 Query 梯度范数 0.01519。
同协议逐题核验题号、图、题型、问题、参考。按图配对bootstrap 5000次seed42，题加权95%百分位区间，未校正。6259题，E减 W3 改对198改错246，−0.7669pp [-1.5081,-0.0164]；减 W3 C-qmap 193/218，−0.3994pp [-1.0868,0.2868]；减 W3 Image-only 194/220，−0.4154pp [-1.0804,0.2583]；减 A1 194/224，−0.4793pp [-1.1757,0.2235]。相对 W3，Where 18/22 −0.9780pp [-3.9216,1.9608]，What 106/126 −0.7849pp [-2.1141,0.5523]，Yes/No 70/96 −0.8320pp [-1.6409,-0.0323]。W3 系消融仅作参照。

## 2026-12-24 22:55:22 D 非线性空间匹配完成
pathvqa_w3_d_answer90_stop10_lr3e4_5ep_seed44，5533f87，PathVQA seed44/data42，W3 6/8/6 λ=0.5，原点积加逐层32维 tanh 图文匹配，1,889,731 参数。90/10，读写3e-4，batch2累积16，epoch5 无额外指令 Validation raw greedy32。exit_code=0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/spatial_reading_20261224_164852_55778/d/eval_validation_no_instruction/epoch_5/。Overall/YN/Free 60.5688/92.096/29.1321，how/other/what/when/where/why 10.8527/7.1429/23.0377/0/75.7946/4.7619。
6259题逐题核验，同 E 配对统计。D减W3 214改对251改错，−0.5911pp [-1.3003,0.1396]；减W3 C-qmap 205/219 −0.2237pp [-0.9189,0.4696]；减W3 Image-only 213/228 −0.2397pp [-1.0018,0.4918]；减A1 223/242 −0.3036pp [-1.0506,0.4608]。较 W3 Where +1题、What −12题、Yes/No −29题。

## 2026-12-24 23:12:54 map_screen_after_55778 完成
8ae1551，PathVQA Validation F1/F2 seed42 固定96图673题，W3、A1 seed44 epoch5，冻结无指令 raw greedy32。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/map_screen_after_55778/{w3,a1}/summary.json，逐图 JSON、binding.json 同目录。exit_code=0。合并地图循环11/17/5、全17、三层等权、同图同步随机置换、同图其他问题地图，均保持原 Gate。相对各自同次 normal，按图配对bootstrap 5000次seed42未校正。列为 Overall/YN/Free/What/Where %，改对/改错/预测变化数，差值pp 95%区间，摘要与偏移相对L2中位数。
- w3 normal 60.7727/92.793/29.412/21.978/75.000；与归档26条不同，412→409题。
- w3 cycle 55.2749/90.390/20.882/12.454/69.231，14/51/201 [-8.1523,-2.8662] .72996/.44331
- w3 only17 61.0698/93.694/29.118/21.978/73.077，8/6/73 [-.9420,1.5760] .58645/.15735
- w3 mean 58.6924/93.393/24.706/16.117/75.000，17/31/151 [-4.4735,.3036] .42145/.26406
- w3 shuffle 56.4636/91.291/22.353/14.286/69.231，14/43/168 [-6.9506,-1.6972] .59739/.32400
- w3 donor 61.3670/93.393/30.000/23.077/73.077，8/4/43 [-.4317,1.7056] .07138/.02501
- a1 normal 62.8529/93.694/32.647/24.908/80.769；归档完全一致。
- a1 cycle 55.5721/90.691/21.176/13.187/67.308，13/62/198 [-10.0878,-4.4708] .71766/.36096
- a1 only17 61.0698/93.393/29.412/21.245/78.846，3/15/82 [-3.3033,-.4105] .55182/.14508
- a1 mean 60.9212/93.093/29.412/21.612/76.923，9/22/83 [-3.4796,-.4405] .41434/.23712
- a1 shuffle 57.2065/90.390/22.353/17.216/69.231，10/48/163 [-8.5049,-2.8831] .65676/.34731
- a1 donor 63.4473/93.694/33.824/26.374/80.769，9/5/70 [-.5823,1.8259] .09582/.05415
两模型同题同供图，剔除 W3 归档差异后647题敏感性分析，同序净变化 W3 −39/−1/−18/−32/+1，A1 −49/−12/−13/−37/+4。only17 干预差 A1减W3 区间全673题 [-3.846,-.473]，647题 [-3.517,0]。仅探索。

## 2026-12-25 A1 overnight 四组完成
f6a2043，根 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/overnight_20261224_233436_411114/，各子目录下 eval_validation_no_instruction/epoch_5/。均 data42、W3 6/8/6 λ=.5、90/10、读写3e-4、batch2累积16、五轮保存3/4/5、仅epoch5无额外指令 Validation raw greedy32。四组及队列 exit_code=0，时间 UTC+8。
- w3_slake_en_a1_seed44_answer90_stop10_lr3e4_5ep，slake_en_a1_seed44，00:39:29，训练3739.5141s，1864963参数，SLAKE 英文 seed44 词级空间地图融合。854/1053=81.10%，CLOSED/OPEN 85.78/77.97，VQA/KVQA 82.52/72.90。
- w3_slake_en_c_qmap_seed44_answer90_stop10_lr3e4_5ep，slake_en_c_qmap_seed44，01:44:01，训练3719.0042s，1815811参数，SLAKE 英文 seed44 共享可学习 Query，保留动态层 Gate。859/1053=81.58%，CLOSED/OPEN 87.20/77.81，VQA/KVQA 82.52/76.13。两组训练4918（空答案 qid 1622 跳过），验证无多余或缺失预测。
- w3_pathvqa_a1_seed45_answer90_stop10_lr3e4_5ep，pathvqa_a1_seed45，04:45:50，训练10154.2229s，1864963参数，PathVQA A1 seed45，3768/6259。Overall/YN/Free 60.2013/91.776/28.7173，how/other/what/when/where/why 8.5271/7.1429/22.7237/0/75.3056/4.7619。
- w3_pathvqa_a1_single17_seed44_answer90_stop10_lr3e4_5ep，pathvqa_a1_single17_seed44，07:44:33，训练9971.0359s，1565699参数，PathVQA A1 seed44 仅17层词级地图独立重训，保留三投影和 Gate，3810/6259。Overall/YN/Free 60.8723/92.16/29.6745，how/other/what/when/where/why 12.4031/7.1429/23.8226/0/74.5721/4.7619。
按题号、文本、参考与图像配对，SLAKE 以 qid 回填验证图像。图像聚类 bootstrap 5000次 seed42 题加权95%百分位区间，未校正。SLAKE A1 减 C-qmap 96图，预测不同107，独占26/31，−0.4748pp [-1.8798,0.9058]。VQA 741/741（各898题，独占23/23），KVQA 113/118（各155题），Position 119/121（183题），Organ 228/228（254题），Abnormality 91/87（132题）。PathVQA 832图，A1-45 减 W3-45 独占219/259，−0.6391pp [-1.3834,0.1125]。A1-44 三层减单层，预测不同1724，独占225/225，0pp [-0.7748,0.7315]。Where 315/305，+2.445pp [-0.7317,5.6235]，What 586/607，YN 2894/2880，Free 916/930。对照 WG/20261223_111249_3868/w3_90_seed45 和 WG/token_reading_20261224_103011_45330/a1。

## 2026-12-25 PathVQA Validation 对错翻转离线诊断
既有 epoch5 无指令，6259题按题号、图、问题、参考答案对齐。根 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/，各目录 eval_validation_no_instruction/epoch_5/pathvqa_comparisons.json。A=token_reading_20261224_103011_45330/a1，B/C=overnight_20261224_233436_411114/{pathvqa_a1_single17_seed44,pathvqa_a1_seed45}，D=20261221_115122_7160/w3，E/F=20261223_111249_3868/w3_90_seed45、46，G/H=after_20261223_111249_3868_seed44/c_image_only、c_qmap。未标seed均44。Overall依次60.8723/60.8723/60.2013/61.1599/60.8404/60.6646/60.8084/60.7925%。
按前/后独占正确，括号内YN。AB 225/225(90/76) Where27/17 What106/127 How2/5，AC 250/208(97/71) Where29/22 What121/114 How3/1，DE 242/222(102/72)，DF 240/209(88/69)，EF 222/211(75/86)，DG 250/228(98/71)，DH 222/199(85/67)。按前独占、后独占、共同对、共同错分组，AB组大小225/225/3585/2224，CDEF各答对105/101/3455/107、129/116/3489/94、113/124/3464/107、104/109/3475/109。DG组250/228/3578/2203，EF各130/124/3456/98、127/114/3461/95。DH组222/199/3606/2232，EF各109/104/3477/118、109/104/3479/105。AB、DG、DH共同错但预测不同1274、1236、1242。仅描述性比较。

## 2026-12-25 W3 三种子答案投票与训练答案频次离线诊断
沿用上一条 D/E/F 同路径同协议 PathVQA Validation seed44/45/46 逐题配对。使用 normalize_pathvqa_answer 后投票，三答各异固定回退44，另列回退45/46敏感性。以下每行依次列三次中正确0/1/2/3次题数，预测有1/2/3种题数，单模型44/45/46和投票回退44/45/46正确数。
Overall 2115/326/347/3471，4126/1252/881，3828/3808/3797，3854/3855/3856（61.5753/61.5913/61.6073%）
YN 120/97/149/2759，2878/246/1，2907/2877/2888，2908/2908/2908
Free 1995/229/198/712，1248/1006/880，921/931/909，946/947/948
What 1772/191/157/428，901/883/764，599/603/587，615/615/619
Where 65/36/34/274，308/70/31，309/312/305，314/315/311
/root/autodl-tmp/dataset/pathVQA/train-*.parquet 共19654行按规范化完整答案统计频次。对照 pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/lora_r8/pathvqa_comparisons.json，历史LoRA-r8 seed44 epoch3 3852/6259，仅探索，预算不匹配。各组依次题量/W3全错/其中LoRA答对/LoRA正确/W3-44正确。全部 0次900/893/2/6/3，1–5次390/365/1/14/15，6+次4969/857/117/3832/3810。What 0次785/781/2/4/1，1–5次345/324/0/9/13，6+次1418/667/78/602/585。Where 409/65/11/321/309，YN 3125/120/26/2895/2907。答案频次与题目难度相关，不能推断因果。未生成新模型或预测文件。

## 2026-12-25 12:34:23 W3 single17 seed44
w3_pathvqa_single17_seed44_answer90_stop10_lr3e4_5ep，8ef7e2e，PathVQA data42，W3仅17层读取，保留三投影和Gate，1565699参数，90/10、读写3e-4、5轮无指令Validation。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261225_093520_427819/pathvqa_single17_seed44/eval_validation_no_instruction/epoch_5/。exit 0，3811/6259=60.8883%，832图95%CI [59.40,62.29]，YN 92.512，Free 29.36，how/other/what/when/where/why 9.3023/7.1429/23.7441/0/73.5941/4.7619，平均TTFT/TPOT/Latency秒0.06336/0.016183/0.111695。
对照 WG/20261221_115122_7160/w3 同协议，按题号、图、问题、答案配对。三层减单层独占正确和图像聚类bootstrap 5000次seed42百分位95%区间pp，Overall 219/202 +0.2716 [-0.3342,0.8653]，YN 82/66 [-0.1894,1.2311]，Free 137/136 [-1.0148,1.0303]，What 111/117 [-1.3499,0.8314]，Where 25/17 [-1.2195,5.1220]。

## 2026-12-25 13:43:36 S2/S1/S5 完成
042961d，/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/s2_s1_s5_after_427819/，exit_code=0。PathVQA W3 90/10，data42，无指令Validation，6259题。
- S2 s2_{44,45,46}.jsonl、s2.json，epoch5三个seed教师强制首token及正文，不重新生成，原Overall 61.1599/60.8404/60.6646%。按答对0/1/2/3次题量2115/326/347/3471，首token跨seed不一致率54.47/93.87/91.93/0.58%，目标首token进前十52.10/97.65/99.71/100%，top1 10.13/34.97/67.34/99.81%。正文NLL中位2.3502/.7576/.3896/.001，首token排名中位9/2/1/1，分差中位−3/−.5/.625/7.125。673道不稳定题625道首选变化，44错316，目标首token排第二196、前十309，开放题错218排第二110。稳定全错开放题1995，44首token正确227、第二252、前十1020，排名中位10。排名按严格更大logit数+1。
- S1 seed44。各子目录/validation/pathvqa_summary.json，列Overall/YN/Free，how/other/what/when/where/why，较epoch5改对/改错，按图聚类配对bootstrap seed42 5000次未校正95%差值区间pp。
avg45 epoch4/5均值 60.7286/92.608/28.9407，9.3023/7.1429/23.1162/7.6923/74.0831/4.7619，74/101 [-.8290,-.0320]
avg345 epoch3/4/5均值 60.9682/92.544/29.4831，9.3023/7.1429/23.7834/0/74.5721/0，113/125 [-.6750,.2953]
late345 epoch3/4/5权重1:2:3 60.9203/92.608/29.3235，9.3023/7.1429/23.4694/0/75.0611/4.7619，77/92 [-.6452,.1584]
- S5 s5.json、s5_raw.json、s5_samples.json，Train seed44 epoch5无更新，无Overall。打乱seed42，YN、What频次≥6、What频次≤5、Where、其他各8批16题。10组配对全参数梯度余弦中位数范围−.015至.020。高低频What Gate −.457、question_context −.221、value −.084，各6/8负，YN对高频What question_context −.352，6/8负。探索性。

## 2026-12-25 PathVQA Validation 答案前缀与冠词 CPU 审计
沿用 WG 下各目录 eval_validation_no_instruction/epoch_5/pathvqa_comparisons.json，无指令 6259题，完整分项沿用各原实验。仅对 Free-form 错题，以规范化字符串空格分词边界比较。列为原Overall正确数、预测为参考严格前缀、参考为预测严格前缀、仅去双方首个a/an/the即可一致、剩余严格后缀。未改评分。
20261221_115122_7160/w3 seed44 3828 29 16 8 27
20261223_111249_3868/w3_90_seed45 3808 18 14 12 29
20261223_111249_3868/w3_90_seed46 3797 15 10 13 35
after_20261223_111249_3868_seed44/c_qmap 3805 20 12 11 30
after_20261223_111249_3868_seed44/c_image_only 3806 20 12 15 29
w3_controls_20261225_093520_427819/pathvqa_single17_seed44 3811 16 16 9 21

## 2026-12-25 14:18:52 M1 PathVQA 评分诊断
c2e20f5，/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/m1_m2_seed44_20261225_141845_445920/m1.json。132份完整Validation raw结果各6259题（91带指令、41无指令，分开记录），按题号/图/文本/参考答案与W3核验，协议齐全者跳过0份。评分不变，补充去英语首冠词EM、规范化空格词袋F1逐题均值、长度、前后缀及词重合错误，所有输出按原始路径索引。无指令W3减各模型图像聚类bootstrap 5000次seed42未校正。下列seed44 epoch5 W3无指令同协议，依次Overall EM/首冠词EM/F1，Free同序，YN/What/Where F1，Overall F1差值95%区间pp。
W3 61.1599/61.2877/63.6039，29.3874/29.6426/34.2682，93.024/27.9039/78.7862
C-qmap 60.7925/60.9682/63.1091，29.2278/29.5788/33.8544，92.448/27.3443/78.7788，[-.169,1.172]
Image-only 60.8084/61.0481/63.1144，29.5469/30.0255/34.1522，92.16/27.7973/78.1191，[-.246,1.220]
Single17 60.8883/61.0321/63.2234，29.3555/29.6426/34.0190，92.512/28.0712/76.1001，[-.237,.978]
C-gate 59.9137/60.0895/62.3845，28.3982/28.7492/33.3327，91.52/27.1256/76.5252，[.457,1.991]

## 2026-12-25 GQA-10K 与 PathVQA 标签离线审计
CPU无模型推理，无Overall。GQA-10K seed42 /root/autodl-tmp/dataset/GQA-10K/{train,val}_balanced_questions.json 使用imageId、answer，PathVQA训练pathVQA/train-*.parquet、验证WG/20261221_115122_7160/w3/eval_validation_no_instruction/epoch_5/pathvqa_comparisons.json使用image_id。按PathVQA规范化，独立文本编码/root/autodl-tmp/model/tokenizer.json无特殊符号。验证非yes/no依次题量/单词均数/token均数/单词题/单token题/训练未见/≤5次/训练中存在更短整词前缀/更长整词延伸/更短token前缀/更长token延伸/首冠词：GQA 3162/1.0481/1.3574/3012/2203/291/799/36/84/109/397/0，Path 3134/2.5846/4.4512/1733/425/900/1290/514/1071/531/1101/106。同图同规范化问题异答案组数/涉及题数/单输出最低错题：GQA训练4/8/4，验证4/8/4；Path验证233/907/516。仅标签风险，未测实际提前终止。

## 2026-12-25 SLAKE-EN 标签与问题复用 CPU 审计
/root/autodl-tmp/dataset/slake/{train,validation}.json，英文非空训练4918/450图，验证1053/96图，像素哈希交集0。按图像哈希和PathVQA规范化问题分组、SLAKE规范化答案，训练7组重复0组异答，验证0组重复。统一PathVQA清洗非Yes/No 695题，词数/独立编码token均1.6576/2.3842，单词489、单token331、未见3、训练≤5次56，训练有更短/更长整词答案83/223，token前缀91/274，首冠词3。SLAKE自身OPEN 631题，按SLAKE清洗未见3，≤5次52。
WG/overnight_20261224_233436_411114/slake_en_{a1,c_qmap}_seed44/eval_validation_no_instruction/epoch_5/slake_predictions.json，SLAKE清洗，A1/C-qmap 854/859正确（81.10/81.58%），VQA 741/741，KVQA 113/118，预测为标准答案严格整词前缀0/2，反向6/5。未见3题均0，1至5次52题答对11/12，6次以上998题843/847。问题文字查表按训练众数，平票字典序最小，未见算错。训练见过997题，查表答对589/1053；VQA 491/898，KVQA 98/155。训练同问仅1种答案176题查表/A1/C-qmap 155/151/152，多答案821题434/673/676，未见56题0/30/31。
SLAKE-EN补充：A1和C-qmap各4题错误为相同词袋顺序不同，未判定医学等价性。未见答案 Lower Right Chest 两题、Upper 一题。

## 2026-12-25 GQA-10K CPU问题查表及区域快测
/root/autodl-tmp/dataset/GQA-10K/ seed42 train/val_balanced_questions.json、val_sceneGraphs.json。训练10000、验证5000，小写合并空白去末尾空格句点。完整问题匹配705，训练答案众数（字典序破平，未见算错）答对169。前0至5个词查表未见逐级缩短至全局众数，各答对903/1222/1355/1358/1426/1426，YN 1838题903/918/927/889/855/862，其他3162题0/304/428/469/571/564。4词Overall 28.52%。仅文本启发式。
按annotations.question映射场景图，0/1/2/3/4对象题798/2547/1336/311/8。同图两题均有框的39024对，353图，30227对无相同对象，跨题框最大IoU中位.035，23945对<.1，按图等权53.84%，317图至少一对。各单对象12847对，334图，11130无共同对象，IoU中位0，9488对<.1，按图等权67.27%，298图至少一对。无模型推理。

## 2026-12-25 VRSBench 训练标注只读筛查（非模型实验）
来源 https://huggingface.co/datasets/xiang709/VRSBench/blob/main/VRSBench_train.json，仅公开训练文件，未读官方测试标注。Python 内存统计，未保留图像和抽样文件。142390条会话中85813条VQA，20260个含VQA的图片文件名。提取[vqa]后问题，小写去末尾问号句点及固定短答后缀，答案小写去首尾空格句点。同文件名同问异答0组。按图片文件名排序random.Random(42)打乱取前1/5开发，未核验同源切片/像素。按各池图片名排序独立重置42打乱，再对图内按原始顺序加载的问题打乱，取前10000/5000（2314/1188个文件）。开发问题原样命中1177，训练问题众数查表平票字典序最小，未见算错485/5000=9.70%。Yes/No 1239/224。非Yes/No 3537题平均1.1733词，单词3024，训练未见263，出现≤5次599，训练存在更短整词前缀386。全量训练标注另按同初始划分68782/17031，开放12140，单词10423，未见411，≤5次950，较短前缀1521。仅开发筛查，不作独立评测。

## 2026-12-25 14:58:28 M2 首次分歧及答案概率诊断
c2e20f5 PathVQA Validation 6259，W3/C-qmap/Image-only/Single17，seed44/data42 epoch5 90/10 无额外指令，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/m1_m2_seed44_20261225_141845_445920/{w3,c_qmap,image_only,single17}.jsonl 和 m2.json。四组逐题目标token完全一致；原EM依次61.1599/60.7925/60.8084/60.8883，沿用M1准确率，教师强制正文NLL不含停止符，题内平均再按题平均。列Overall/Free/What/Where/YN NLL、整体/Free结束符NLL，开放错误首次替换/停止/续写/复算完全匹配，历史短答/复算同位置停止/其中gap≤1/中位gap，分歧位置不一致（全量/Free）。
W3 1.04350/1.84053/1.92771/.50113/.24418，.18627/.35972，2145/27/21/20，29/26/5/2.5625，69/52
C-qmap 1.06033/1.87061/1.97072/.48385/.24771，.19542/.38274，2180/21/17/0，20/20/1/4.9375，5/5
Image-only 1.05561/1.88877/1.98507/.51758/.22006，.18629/.36650，2169/20/19/0，20/20/1/5.0625，3/3
Single17 1.03950/1.83757/1.92825/.50726/.23913，.19407/.37834，2175/16/21/2，16/15/3/2.625，7/7
W3减后三组开放题按图配对bootstrap 5000次seed42未校正95%区间[-.05798,-.00248]/[-.07502,-.02071]/[-.02385,.02945]，整体[-.03472,.00020]/[-.03103,.00736]/[-.01332,.0218]。四组任一复算分歧位置与历史字符串重编码不一致共82题，剔除后3069开放题差−.03139/−.04915/+.00528，区间[-.05897,-.00311]/[-.07629,-.02019]/[-.02038,.03145]。开放题首token NLL 3.3033/3.4213/3.4273/3.3279，首token对1152/1116/1131/1142，首位对正文NLL贡献1.0252/1.0545/1.0533/1.0199。开放历史共同错误2081/2056/2077题上W3平均差−.04863/−.06071/+.00667。W3开放错2213题首次分歧在首位复算1965，历史重编码1983。

## 2026-12-25 M2 追加首位竞争离线统计
同 M2 目录及原四组PathVQA seed44 epoch5。开放题3134中，错且首位目标rank2、logit落后≤1，W3/C-qmap/Image-only/Single17为221/249/244/236，其中正确前缀下后续含停止位全为top1且历史首位分歧182/202/191/196。已答对、首位top1领先≤1的221/251/267/257。W3按参考正文1/2/3+ token分组425/579/2130，候选15/43/163，后续全中12/39/131。多token W3与C-qmap首位正确845/819，整题正确629/631。教师强制分析，不是新增推理准确率。
## 2026-12-25 EndoVis-18-VQLA CPU验收
/root/autodl-tmp/dataset/EndoVis-18-VQLA/ready.json，15:03:25，原作者问答框，HF BeileiCui/EndoVis18 train左帧，2007张1280×1024，2788121861字节，训练1560帧9014题，验证序列1/5/16共447帧2769题，SHA256无交集。按训练同问答案众数平票字典序最小，验证1600/2769，器官447/447，状态604/1161，位置549/1161。原始坐标4条末项大于1025，未修改。

## 2026-12-25 18:20:36 W3 S4-B 完成
w3_s4_b_seed44_answer90_stop10_lr3e4_5ep，e8dcc3c，PathVQA seed44/data42，5轮90/10，读写3e-4，开放题首token hinge margin=1 lambda=.1，全批平均。无额外指令 Validation epoch5，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_s4_20261225_151844_449279/b/eval_validation_no_instruction/epoch_5/。Overall 3806/6259 60.8084% [59.3513,62.201]，Yes/No 92.192，Free 29.515，how/other/what/when/where/why 10.8527/7.1429/23.1947/0/77.7506/4.7619。
相对WG/20261221_115122_7160/w3按题号、图、问题、答案配对，改对/改错和图像聚类bootstrap 5000次seed42未校正95%差值区间pp：Overall 202/224 [-1.0213,.3442]，YN 62/88 [-1.5688,-.0641]（yes净−5、no净−21），Free 140/136 [-.9949,1.2720]，What 106/114 [-1.5281,.9423]，Where 28/19 [-.9804,5.6098]。按M2 W3-44筛选，B/W3-45/W3-46在221首位窄负开放题答对58/56/50，182后续全中子集57/56/50，221窄胜保留139/136/127。后验描述。

## 2026-12-25 21:21:36 W3 S4-A 完成
w3_s4_a_seed44_answer90_stop10_lr3e4_5ep，e8dcc3c，PathVQA seed44/data42，5轮90/10，读写3e-4，首位正文CE双倍按N+1归一，单token直接权重不变。无额外指令 Validation epoch5，A及队列exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_s4_20261225_151844_449279/a/eval_validation_no_instruction/epoch_5/。Overall 3782/6259 60.4250% [58.9069,61.8329]，Yes/No 92.128，Free 28.813，how/other/what/when/where/why 10.0775/0/22.9592/0/74.3276/4.7619。
相对WG/20261221_115122_7160/w3按题号、图、问题、答案配对，改对/改错和图像聚类bootstrap 5000次seed42未校正95%差值区间pp：Overall 215/261 [-1.4750,.0317]，YN 68/96 [-1.6812,-.0948]（yes净−22、no净−6），Free 147/165 [-1.7443,.6450]，What 120/134 [-1.8943,.7897]，Where 22/27 [-4.6119,2.1846]。相对B总201/225，YN 75/77，Free126/148。M2 W3-44定义的221首位窄负救回57，182后续全中救回56，221窄胜保住118。W3/B/A开放题单token 292/284/281（425），多token 629/641/622（2709）。

## 2026-12-25 22:21:07 cross6 gqa_base
6100971，GQA-10K Validation，/root/autodl-tmp/model 零样本基座，无训练seed或epoch，原问题贪心32，长边≤640，忽略大小写、空白差异和末尾英文句点。exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/cross6_20261225_214127_459912/gqa_base/eval_validation_no_instruction/base/
Overall 606/5000 12.12%，choose 251/635 39.5276%，verify 18/1087 1.6559%，query 323/2496 12.9407%，logical 14/625 2.24%，compare 0/157。4184条超过5词，2881条未精确匹配但含完整参考答案词串（不能视为正确）。附加离线诊断：参考答案为yes/no的1838题，严格匹配32，忽略开头空白和星号后以独立yes/no开头1649，首词判对1415/1838，未命中按错计。仅分析格式影响。

## 2026-12-25 M2 追加 EOS 与第二名续词离线核查
复用 c2e20f5 PathVQA Validation seed44/data42 epoch5 90/10 无指令 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/m1_m2_seed44_20261225_141845_445920/{w3,c_qmap,image_only,single17}.jsonl，无新推理，Overall EM 依次61.1599/60.7925/60.8084/60.8883%。开放题EM错、非空词级严格前缀、历史与复算分歧位置相同且复算停止 → 目标rank2 → gap≤1 → 教师强制余下含停止全中，W3 26/8/5/2，C-qmap 20/4/1/0，Image-only 20/1/0/0，Single17 15/5/3/2。W3五例停止/目标概率 .5943/.3604、.5643/.2665、.5183/.4036、.5880/.4041、.2709/.1280，末两例余下全中。后验诊断，未改变评分。

## M2 paired audit · PathVQA Validation seed44/data42 epoch5 90/10 无指令
离线复用 c2e20f5 的 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/m1_m2_seed44_20261225_141845_445920/{w3,c_qmap,image_only,single17}.jsonl 及原始 comparisons。逐题核验 ID、图、题面、参考文本与目标序列。完整各组各分项、95%区间和复算代码见本地 M2_paired_audit.md。无新推理。四组依次 Overall EM 61.15993/60.79246/60.80844/60.88832，词F1 63.60388/63.10908/63.11442/63.22343，正文教师强制逐题平均NLL 1.04350/1.06033/1.05561/1.03950。Free EM 29.38736/29.22782/29.54690/29.35546，NLL 1.84053/1.87061/1.88877/1.83757。
W3−C-qmap 按图配对 bootstrap 5000次 seed42，未校正。共同错2232题中开放2081题738图，NLL胜1129负952，均差−.04863 [−.08363,−.01597]，几何平均概率差+.52110pp [.04466,1.01663]，算术平均+.03268pp，sigmoid差+.29927pp，词F1差+.26152pp，后三者区间跨零。1962多token共同错，首位NLL差−.18018 [−.24918,−.10930]，其余正文−.00358 [−.02756,.02166]。共同错YN 151题NLL差+.08655 [−.20403,.37482]。开放题仅W3对137，仅C对132，两者都对784。后验子集仅诊断，保留既有EM。

## 2026-12-25 22:46:01 cross6 endovis_base
6100971，EndoVis-18-VQLA Validation，/root/autodl-tmp/model 零样本基座，无训练seed或epoch。原问题贪心32，长边≤640，忽略大小写、空白差异、末尾英文句点，连字符和下划线转空格。exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/cross6_20261225_214127_459912/endovis_base/eval_validation_no_instruction/base/
Overall 0/2769 0.00%，organ 0/447，location 0/1161，state 0/1161，non_organ 0/2322。无空答，1006种输出，2628条超过5词。71条含完整参考词串均为状态题，不能视为正确。器官题参考均kidney，回答324提及liver，0提及kidney或renal。格式与内容偏差并存。

## EndoVis-18-VQLA train-only majority audit
CPU确定性统计，无seed/epoch，源 /root/autodl-tmp/dataset/EndoVis-18-VQLA/{train,validation}.json。训练9014按题型或原始问题字符串查最高频答案，同频取字典序最小，验证2769，无未见键，序列1/5/16，不用图像或框。输出为本条，无独立预测文件。type_majority (3键) 1256/2769 45.3593%，organ 447/447，state 479/1161，location 330/1161，non_organ 809/2322。question_majority (17键) 1600/2769 57.7826%，organ 447/447，state 604/1161，location 549/1161，non_organ 1153/2322。事后探索性数据偏差检查。

## 2026-12-26 00:05:19 cross6 endovis_w3
w3_endovis_w3_seed44_answer90_stop10_lr3e4_5ep，6100971，EndoVis-18-VQLA seed44/data42 W3 90/10 读写3e-4 batch2累积16修正，epoch5 Validation 无额外指令贪心32，长边≤640，同Base规范化，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/cross6_20261225_214127_459912/endovis_w3/eval_validation_no_instruction/epoch_5/
Overall 1743/2769 62.9469%，organ 447/447 100%，state 595/1161 51.2489%，location 701/1161 60.3790%，non_organ 1296/2322 55.8140%。超过5词0条。相对按训练原问题众数基线，location改对219改错67，seq_1/5/16净+36/+66/+50，state改对173改错182，分序列净−34/+3/+22。仅作偏差诊断。

## 2026-12-26 cross6 完成与配对复核
6100971，seed44/data42，W3 90/10 读写3e-4，batch2修正累积16，5轮，epoch5 Validation 原问题贪心32，长边≤640，沿用各自Base规范化。C-qmap只替换空间Query为问题无关，保留动态Gate。共同路径 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/cross6_20261225_214127_459912/{mode}/eval_validation_no_instruction/epoch_5/summary.json 和 predictions.json。各项 exit 0。
01:25:12 endovis_c_qmap，w3_endovis_c_qmap_seed44_answer90_stop10_lr3e4_5ep，EndoVis-18-VQLA Overall 1729/2769 62.4413%，organ 447/447 100%，state 555/1161 47.8036%，location 727/1161 62.6184%，non_organ 1282/2322 55.2110%。
02:30:50 gqa_w3，w3_gqa_w3_seed44_answer90_stop10_lr3e4_5ep，GQA-10K Overall 3654/5000 73.08%，choose 583/635 91.8110%，verify 970/1087 89.2364%，query 1442/2496 57.7724%，logical 547/625 87.52%，compare 112/157 71.3376%。
03:35:42 gqa_c_qmap，w3_gqa_c_qmap_seed44_answer90_stop10_lr3e4_5ep，GQA-10K Overall 3671/5000 73.42%，choose 580/635 91.3386%，verify 962/1087 88.5005%，query 1462/2496 58.5737%，logical 549/625 87.84%，compare 118/157 75.1592%。
按ID、问题、文件、参考及题型配对。W3独对/C独对，按图5000次配对bootstrap seed42，未校正95%区间pp。EndoVis 447帧 Overall 162/148 [−.749,1.770]，location 64/90 [−4.296,−.173]，state 98/58 [1.300,5.622]，organ全同。seq1/5/16位置净−13/−19/+6，状态+16/+40/−16，按帧区间未计同一视频时序相关。GQA 374图 Overall 219/236 [−1.197,.481]，choose 17/14 [−1.364,2.319]，verify 30/22 [−.578,2.074]，query 144/164 [−2.206,.618]，logical 14/16 [−2.142,1.526]，compare 14/20 [−10.494,3.269]。

## 2026-12-26 15:09:44 w3_r1_seed44_answer90_stop10_lr3e4_5ep
aac0188，PathVQA seed44/data42，W3 C-qmap 加逐层64通道 1+0.5*tanh 零初始化门，1840579参数，90/10，读写及新分支3e-4，batch2修正累积16。固定epoch5，无额外指令 Validation greedy32，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_read_20261226_120915_483577/r1/eval_validation_no_instruction/epoch_5/
Overall 3773/6259 60.2812%，YN 91.7760%，Free 28.8768%，how/other/what/when/where/why 11.6279/7.1429/23.0377/0/73.8386/0，开放题型宏平均19.2745%。相对 WG/after_20261223_111249_3868_seed44/c_qmap，按题号图问题参考配对，图像聚类bootstrap 5000次seed42未校正95%差值区间pp。Overall改对193改错225，−0.5113 [−1.1594,.1588]，YN 70/91 [−1.4688,.1262]，Free 123/134 [−1.4066,.6706]，Where 18/28 [−5.6235,.7335]。未达3868题。

## 2026-12-26 R1 通道门与问题摘要 CPU 离线监控
PathVQA Validation seed44/data42 无额外指令，同上 R1 epoch5 EM 60.2812、C-qmap epoch5 60.7925，另含R2 epoch4训练中检查点无本次评分。源 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/ 下 w3_read_20261226_120915_483577/{r1,r2} 与 after_20261223_111249_3868_seed44/c_qmap 的 train.log、v1_diagnostics.jsonl、checkpoints/epoch_*/visual_selection_prefix.pt、R1 preflight_ablation_roundtrip 和原比较文件。使用 /root/autodl-tmp/model 的 tokenizer.json 与词嵌入表，CPU FP32复算原问题轻量编码和门值，无视觉前向、新生成或评分改动。仅台账记录。
每20步loss日志按epoch所在轮取均值，C 1.3185/.9998/.8952/.8030/.7172，R1 1.3401/1.0090/.8993/.8107/.7273，R2前四轮1.3133/.9990/.8864/.7878。R1新分支154个梯度采样均非零，末轮中位.00928。R1相对C的Yes/No净−11/−10。
6259题，R1门偏移0.5*tanh均方根.19718，去每通道均值后能量占80.23%，|tanh|>.95占2.76%。按题中心化PCA，R1初始化/ep3/ep5摘要PC1占32.96/99.26/99.10%，C ep5 99.69%，R2 ep4 99.04%。R1文本投影后按词平均PC1初始32.85%，ep5 95.86%，卷积后均值96.80%，归一化后均值87.13%（仅对照，实际池化值取未归一化分支）。R1 ep5与R2 ep4门输出tanh的PC1分别99.34/99.53%，按原问题去重2713条后99.66/99.64%，逐题L2归一后97.68/98.03%，逐通道标准化后86.25/94.23%。以原问题字符串排序去重索引mod5分折，层门beta线性拟合各自通道门，折外总R² 0.975822/0.994002。反映门值可预测性，不代表对视觉向量的调制冗余或因果掉分。

## 问题摘要 PC1 门值敏感性 CPU 离线复核
沿用上一条 M2之后的 R1 通道门诊断源、PathVQA Validation 6259题 seed44/data42，C-qmap与R1 epoch5、R2 epoch4。原始EM依次60.7925/60.2812/未评；无新生成或干预准确率。按各检查点在同一验证集估计中心与主轴，保留均值，仅重算门控。只留PC1 / 去PC1 / 只留均值时，Layer Gate 对原值平均TV依次 C .00473/.39679/.39789，R1 .02355/.44935/.45043，R2 .01368/.34128/.34303。只留PC1最大层变化率 .032%/18.629%/25.403%，R1/R2 新通道门平方误差除以跨题总离差平方和 .002443/.003357。仅描述门值，未检验任务充分性。输出本条。

## 2026-12-26 18:11:38 w3_r2_seed44_answer90_stop10_lr3e4_5ep
aac0188 训练，PathVQA seed44/data42，W3 C-qmap + 各层秩32动态Value残差，tanh门、升维零初始化，2,080,003参数。90/10，读写与新增分支3e-4，batch2修正累积16。固定epoch5，无额外指令 Validation greedy32，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_read_20261226_120915_483577/r2/eval_validation_no_instruction/epoch_5/
Overall 3807/6259 60.8244%，YN 91.9360%，Free 29.8022%，how/other/what/when/where/why 10.8527/7.1429/23.5871/0/77.5061/4.7619，开放题型宏平均20.6418%。相对 WG/after_20261223_111249_3868_seed44/c_qmap，按题号图问题参考配对，图像聚类bootstrap 5000次seed42未校正95%差值区间pp。Overall改对184改错182，+0.0319 [−.6010,.6997]，YN 64/80 [−1.2274,.1965]，Free 120/102 [−.4288,1.6011]，Where 21/16 [−1.4706,4.1463]，What 96/85 [−.7084,1.5308]。未达3868题。

## 2026-12-26 18:25:35 pc1_after_483577 三组成功 exit 0
fd315d0，PathVQA Validation，冻结 C-qmap、R1、R2 seed44/data42 epoch5，分别用6259条无标签验证问题拟合均值和PC1，固定seed42的96图673题无额外指令greedy32。仅改辅助问题摘要，基座问题原样。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/pc1_after_483577/{c_qmap,r1,r2}/summary.json、binding.json及逐图JSON。三个normal与归档预测不一致数均0。顺序normal/均值+PC1/均值+残差/均值。相对normal改对/改错/文本改变，差值区间按图配对bootstrap 5000次seed42未校正95% pp。
c_qmap PC1 99.6937%，Overall 409/408/385/382（60.7727/60.6241/57.2065/56.7608%），YN(333)305/305/295/295，Free(340)104/103/90/87，What(273)61/61/60/57，Where(52)42/41/30/30。三干预1/2/20 [−.691,.313]，22/46/184 [−6.211,−1.022]，19/46/178 [−6.767,−1.351]。
r1 PC1 99.0957%，Overall 412/411/378/380（61.2184/61.0698/56.1664/56.4636%），YN 304/305/303/303，Free 108/106/75/77，What 68/66/46/49，Where 40/40/29/28。三干预1/2/34 [−.884,.436]，21/55/223 [−7.869,−2.413]，22/54/222 [−7.542,−2.183]。
r2 PC1 99.0174%，Overall 424/422/384/384（63.0015/62.7043/57.0579/57.0579%），YN 308/308/305/305，Free 116/114/79/79，What 71/69/54/54，Where 44/44/24/24。三干预1/3/27 [−1.101,.299]，15/55/200 [−8.554,−3.216]，15/55/198 [−8.554,−3.216]。
残差+均值相对均值三模型改对/改错/文本改变为5/2/26、2/4/25、0/0/15。单种子冻结干预反映当下依赖，不能确定更高维训练能否改善。

## 2026-12-26 SLAKE English C-qmap 问题摘要 PCA 与门控 CPU 诊断
w3_slake_en_c_qmap_seed44_answer90_stop10_lr3e4_5ep，seed44/data42，W3 C-qmap，原英文无指令 Validation epoch5 859/1053=81.58%，CLOSED/OPEN 87.20/77.81，VQA/KVQA 82.52/76.13。无新推理准确率。源 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/overnight_20261224_233436_411114/slake_en_c_qmap_seed44/ 下 preflight_ablation_roundtrip、checkpoints/epoch_{3,4,5} 和 eval_validation_no_instruction/epoch_5/slake_comparisons.json。只读CPU FP32，用原tokenizer与词向量复算辅助摘要和层门控，核验英文qid和题面，训练4918题，验证96图1053题，文本去重318。无图像或生成前向，数值输出本条。
验证集中心化PCA，初始/3/4/5轮PC1 14.5253/55.0558/57.9517/59.8947%，前二累计24.4918/83.3924/88.0167/89.3671%。第五轮PC1训练58.1813%、验证去重58.8448%、逐题L2归一55.7943%，OPEN/CLOSED 62.3284/60.1768%。验证均值Gate(5/11/17) .21258/.42185/.36557，样本标准差.01056/.01149/.00831，1053题最大权重均在11层，第三轮963题在11层90题在17层。留PC1/去PC1/仅均值相对正常平均TV .00667/.00864/.01243，留前二 .00026，门值误差平方和/跨题离差平方和 .00049；训练问题拟合前二投影验证TV .00025，相对误差 .00046。描述性结果，不推断准确率影响。

## 2026-12-26 slgate_726cad0  S0–S3 冻结门控诊断
diagnostics.slake_gate_screen，726cad0，SLAKE English Validation 96图1053题，W3 C-qmap seed44/data42 epoch5 answer90/stop10 读写3e-4。根目录 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/，源 overnight_20261224_233436_411114/slake_en_c_qmap_seed44/checkpoints/epoch_5，输出 slgate_726cad0/binding.json、slgate_726cad0/{s0,s1,s2,s3}/slake_{summary,comparisons}.json 和 slgate_726cad0.log。无额外指令 greedy32 raw normalized EM，基座保留原问题，固定项由4918条英文训练问题估计或三层等权。依次为5/11/17层。配对按qid，变化按归一化答案，差值单位pp，按图有放回配对bootstrap 5000次seed42百分位95% CI，未校正。分项依次 OPEN/631、CLOSED/422、VQA/898、KVQA/155、Position/183。
S0 原动态门控，平均 .212577/.421850/.365574，859/1053=81.58%，分项491/368/741/118/121（77.81/87.20/82.52/76.13/66.12%），与存档逐题一致。
S1 固定训练平均问题摘要，门控 .212505/.420986/.366508，859/1053=81.58%，分项491/368/741/118/121，相对S0改对5改错5答案变化18，0.0000 [−0.5097,0.5470]。OPEN、CLOSED、Position各改对/改错1/1、4/4、1/1。
S2 固定训练门控概率均值 .212667/.420920/.366413，860/1053=81.67%，分项489/371/741/119/121（77.50/87.91/82.52/76.77/66.12%），相对S0改对4改错3答案变化16，+0.0950 [−0.3941,0.5935]。OPEN、CLOSED、Position各改对/改错0/2、4/1、1/1。S1与S2间22个归一化答案不同。
S3 三层等权，856/1053=81.29%，分项489/367/738/118/119（77.50/86.97/82.18/76.13/65.03%），相对S0改对3改错6答案变化18，−0.2849 [−0.7737,0.1901]。OPEN、CLOSED、Position各改对/改错2/4、1/2、2/4。Position差值−1.0929 [−3.8251,1.6043]。
19:15:09启动，S0–3分别19:17:19、19:19:22、19:21:24、19:23:26写出，SUITE_DONE，保持开机。三项Overall区间均跨0，单seed冻结推理对逐题层门控依赖弱，训练作用及跨seed稳健性待验证。

## 2026-12-26 22:54:34 w3_r3a_seed44_answer90_stop10_lr3e4_5ep
9f08a49，PathVQA seed44/data42，C-qmap + W3，5/11/17层各自32维patch匹配原问题词、逐通道tanh乘性调制、GELU后按原patch地图池化、零初始化上投影残差。2,166,019可训练参数，90/10，读写及新分支3e-4，batch2修正累积16。epoch5无指令Validation greedy32 raw，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_read_20261226_195023_497190/r3a/eval_validation_no_instruction/epoch_5/
Overall 3825/6259=61.1120%，832图95% CI [59.6843,62.5145]。YN 92.7040%，Free 29.6107%，how/other/what/when/where/why 9.3023/7.1429/23.5871/0/76.5281/4.7619，开放宏平均20.2204%。相对WG/after_20261223_111249_3868_seed44/c_qmap同期无指令，逐题核对ID、图片、问题、参考及类型，按图配对bootstrap 5000次seed42未校正95%差值区间pp。Overall改对217改错197，+0.3195 [−0.325,0.959]，YN 82/74 [−0.539,1.037]，Free 135/123 [−0.601,1.392]，What 116/105 [−0.655,1.538]，Where 17/16 [−2.451,2.941]，How 2/2，其余0/0。距净增1pp门槛3868题差43题。

## 2026-12-26 23:32:22 w3_r3b_seed44_answer90_stop10_lr3e4_5ep 用户要求中止
9f08a49 PathVQA seed44/data42，R3-A 同协议，改为逐patch动态32×32矩阵交互，2,264,323参数，计划5轮无指令Validation。最后显示670/3075步，SIGTERM exit143，未评估，Overall和分项均无。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_read_20261226_195023_497190/r3b/{train.log,v1_diagnostics.jsonl,exit_status.txt}。前580步29条非零步采样新增分支梯度范数均值0.01015，不能推断最终效果。

## 2026-12-26 PathVQA Validation seed44 CPU 归档复核 W3 / LoRA-r2 / LoRA-r8 / CoCoOp
沿用原始无指令greedy32 raw归档，不重训。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/ 下 阶段一/WG/20261221_115122_7160/w3/eval_validation_no_instruction/epoch_5 和 qdpt7_baselines_no_instruction_seed44_20261215/{lora_r2,lora_r8,cocoop} 的 pathvqa_{comparisons,summary}.json，轮数5/5/3/3。核对题号、图、问题、参考。按相同图ID和题面参考不唯一排除907条；训练19654条answer转小写合并空白计数，按参考完整字符串分层。结果存本条。
按上述顺序 Overall 61.1599/61.1120/61.5434/59.6261%；YN/3125正确2907/2863/2895/2845，Free/3134正确921/962/957/887，无冲突Free/2234正确698/748/738/675。0次/822正确3/6/6/5，1–5次/302正确15/16/14/11，6+次/1110正确680/726/718/659。四者共同错误811/278/268。单词参考分层79题2/3/4/2，82题9/8/9/4，915题595/611/613/572。未见答案按小写连续词序列包含参考9/13/13/12，词多重集F1均值12.41/12.77/12.69/12.52%（正则词元，探索性）。
相对W3按图配对percentile bootstrap 5000次seed42未校正95% CI pp，依次r2/r8/CoCoOp。Overall [−.874,.739]/[−.439,1.236]/[−2.303,−.761]，0–5次改对/改错12/8、9/7、7/9，区间[−.375,1.140]/[−.542,.930]/[−.898,.524]，6+次115/69、110/72、63/84，区间[1.026,7.387]/[.281,6.482]/[−4.430,.550]。训练轮次不完全匹配，单种子探索性，Base另记。

## 2026-12-27 00:39:14 base_no_instruction_20261226_2333 及CPU逐题分析
2026-12-26 23:33:31启动，PathVQA Validation，原始 /root/autodl-tmp/model，backend base，无适配器、无训练seed或epoch，原问题 greedy temperature0 raw max_new_tokens32。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/base_no_instruction_20261226_2333/ 下pathvqa_summary.json、pathvqa_comparisons.json、pathvqa_progress.jsonl，同级.log。6259/6259 ok，全部32 tokens，平均请求0.618945s。官方归一EM 0/6259=0%，YN、Free、每题型和开放宏均0，832图bootstrap区间[0,0]。判断题按首个正则词诊断2764/3125以yes或no起始，1757/3125正确。开放题正则词平均20.69，参考词序列连续包含224/3134，剔除问题中已含参考后212次，包含不等于答对。
沿用上条分层和ID图题参考配对，排冲突后2234题Base连续包含158，0/1–5/6+次分层822/302/1110题分别12/13/133，去题中包含后11/9/127。未见组Base平均输出20.75词，词重叠F1/召回5.51/13.98%，W3平均3.04词，12.41/11.39%。79题单词未见参考Base/W3/r2/CoCoOp包含8/7/8/6。冻结Base长答与微调短答格式不同，不能据此判定遗忘。
9份微调预测为上条W3、r2、r8、CoCoOp，加WG/20261223_111249_3868/w3_90_seed{45,46}、WG/after_20261223_111249_3868_seed44/{c_qmap,c_image_only}、WG/w3_read_20261226_195023_497190/r3a，新增5份均无指令epoch5。9份全对3132、分歧1292、全错1835；逐条事后取优4424，同图同问整组挑一个最优检查点4286。非冲突未见/低频/高频全错808/272/235，分歧14/26/397。W3种子44/45/46分歧673，W3/C-qmap/Image-only种子44分歧655，共413题重合。两组同图同问事后取优4087/4074。W3-44对R3-A正误变化421，298落在W3换种子分歧区，R3-A救回三种子皆错59、损失三种子皆对64。以上只诊断覆盖度和分歧，非可部署分数或可达上限。

## 2026-12-27 GQA-10K W3 vs C-qmap 同图换目标 CPU 归档诊断
cross6_20261225_214127_459912，seed44/data42，epoch5，差异为动态/共享空间Query，均保留问题层门控。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/cross6_20261225_214127_459912/{gqa_w3,gqa_c_qmap}/eval_validation_no_instruction/epoch_5/{predictions,summary}.json。以/root/autodl-tmp/dataset/GQA-10K/val_balanced_questions.json和val_sceneGraphs.json核对。原问题无指令，greedy32，max_edge640，逐题ID图文件哈希、题文、参考、评分已核实。统计输出本条，未训练或推理。W3减C-qmap，按原始imageId簇配对bootstrap 5000次seed42，双侧百分位95% CI pp，单种子、探索性未做多重校正。
Overall 374图5000题 3654/3671=73.08/73.42%，独占正确219/236，−0.340 [−1.197,0.481]。语义分组题量 W3/C-qmap答对和差值CI：attr1641 1322/1333 [−2.124,0.795]，cat308 193/204 [−7.561,0.614]，global142 97/96 [−4.487,6.000]，obj600 532/536 [−2.481,1.235]，rel2309 1510/1502 [−0.979,1.661]。结构分组 choose635 583/580，compare157 112/118，logical625 547/549，query2496 1442/1462，verify1087 970/962，均跨零。
同图内两两组合，单问 annotations.question 唯一有效对象作目标代理，12847对中9488对IoU<0.1（73.854%）。同对象1717对双对982/956，不同对象11130对6148/6213；低重叠298图2358道去重题1785/1790，9488对双对5198/5239 −0.432 [−2.667,1.892]。进一步要求答案不同，297图2337道去重题1767/1773，8540对双对4494/4544=52.623/53.208%，独占477/527，−0.585 [−2.834,1.812]。其中双属性227图1020题864/861，1915对双对1369/1360 +0.470 [−2.553,3.558]。同全局组名且不同目标低重叠异答案284对72/82，双属性子集73对38/38。单目标定义改fullAnswer或全部标注并集，低重叠异答案10873对5766/5727、5643对3288/3287，差值区间均跨零。配对不等于真实交换输入，不能据此证明无效或等效。

## 2026-12-27 gate4 前三组完成，第四组运行中
56540a9 PathVQA data42 W3，90/10 读写3e-4 五轮batch2修正累积16，epoch5无指令Validation greedy32 raw，均exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261227_005957_507870/{pathvqa_c_qmap_seed45,pathvqa_c_qmap_seed46,pathvqa_c_image_only_seed45}/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons}.json。依次记录Overall（832图95% CI，2000次seed42），YN/Free，how/other/what/when/where/why，开放宏平均，均%。
04:00:50 w3_pathvqa_c_qmap_seed45_answer90_stop10_lr3e4_5ep，seed45共享空间Query保留问题门控，3770/6259 60.2333 [58.7013,61.6546]，91.7760/28.7811，10.0775/7.1429/22.5667/0/76.2836/4.7619，20.1388。
07:03:28 w3_pathvqa_c_qmap_seed46_answer90_stop10_lr3e4_5ep，seed46同上，3793/6259 60.6007 [59.1758,62.0111]，91.9040/29.3874，10.8527/7.1429/23.3516/0/75.7946/4.7619，20.3173。
10:04:31 w3_pathvqa_c_image_only_seed45_answer90_stop10_lr3e4_5ep，seed45共享空间Query和固定层权重，3784/6259 60.4569 [58.9452,61.8592]，91.6160/29.3874，9.3023/7.1429/23.3124/0/76.5281/4.7619，20.1746。
CPU按题ID/图/题面/参考配对，固定种子后对图聚类bootstrap5000次seed42，未校正95% CI pp。W3 60.8883±0.2511 vs C-qmap 60.5422±0.2842，44/45/46净+23/+38/+4，均+0.3462 [−0.0372,0.7254]，YN +0.4587 [0.0320,0.8800]，Free +0.2340 [−0.4302,0.8492]，Where −0.6520 [−2.5203,1.2225]。C-qmap减Image-only仅44/45净−1/−14，W3减Image-only净+22/+24。待46完成后汇总。

## 2026-12-27 13:05:15 w3_pathvqa_c_image_only_seed46_answer90_stop10_lr3e4_5ep 与 gate4 完成
56540a9，PathVQA seed46/data42，W3共享空间Query与固定可学习层权重，90/10读写3e-4，batch2修正累积16，epoch5无指令Validation greedy32 raw，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261227_005957_507870/pathvqa_c_image_only_seed46/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons}.json。3771/6259 60.2492% [58.7727,61.6139]（832图2000次seed42），YN 91.9680%，Free 28.6216%，how/other/what/when/where/why 8.5271/7.1429/22.7237/0/74.5721/4.7619，开放宏19.6213%。
同套目录 paired_gate4.json。44/45/46，W3/C-qmap/Image-only均值±样本SD 60.8883±0.2511/60.5422±0.2842/60.5049±0.2827%。固定三种子按题取平均差再按图配对bootstrap 5000次seed42，未校正95% CI pp。W3减Image-only逐seed净+22/+24/+26，均+0.3834 [−0.0530,0.8036]；YN+0.5867 [0.1180,1.0722]，Free+0.1808 [−0.5437,0.8761]，What+0.1962，Where−0.0815。C-qmap减Image-only净−1/−14/+22，均+0.0373 [−0.3730,0.4521]。W3减C-qmap均+0.3462 [−0.0372,0.7254]。C-gate尚待补齐。

## 2026-12-27 16:07:51 w3_pathvqa_c_gate_seed45_answer90_stop10_lr3e4_5ep
6dc4766，PathVQA W3 seed45/data42，C-gate 使用问题条件空间Query与全样本共享可学习层权重，5轮90/10读写3e-4，batch2修正累积16，仅epoch5无指令Validation greedy32 raw，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261227_114524_525692/pathvqa_c_gate_seed45/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons}.json。3729/6259=59.5782%，832图95% CI [58.1326,60.9853]（2000次seed42），YN 91.648%，Free 27.6005%，how/other/what/when/where/why 10.8527/7.1429/21.6641/0/72.6161/4.7619，开放题型宏19.5063%。
CPU中期复核：diagnostics.pathvqa_gate4 读取44、45八组预测核对协议、题号、图、题面、参考和题型。固定种子，图像聚类配对bootstrap 5000次seed42未校正百分位95% CI，单位pp。45 W3减C-gate改对267改错188 +1.2622 [0.51473,2.00584]；C-gate减Image-only改对208改错263 −0.8787。W3−C-qmap−C-gate+Image-only 交互项44 +1.2622 [0.29029,2.20817]，45 +1.4859 [0.41715,2.55269]，两种子平均+1.3740 [0.67004,2.06877]。分组交互均值 YN +0.7360，Free +2.0102，What +2.0801，Where +2.5672。交互与完整模型相对Image-only净增益分别报告；待46后以三种子为准。

## 2026-12-27 19:11:44 w3_pathvqa_c_gate_seed46_answer90_stop10_lr3e4_5ep 与2×2汇总完成
6dc4766，PathVQA W3 seed46/data42，C-gate 动态空间Query、共享可学习层权重，5轮90/10读写3e-4，batch2修正累积16，epoch5无指令Validation greedy32 raw，exit 0。目录 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261227_114524_525692/ 下 pathvqa_c_gate_seed46/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons}.json 及 paired_factorial.json。3755/6259=59.9936%，832图95% CI [58.5385,61.4213]（2000次seed42），YN 92.064%，Free 28.0153%，how/other/what/when/where/why 12.4031/7.1429/22.2135/0/71.8826/4.7619，开放宏19.7340%。W3对C-gate46改对254改错212，+0.6710pp [−0.11092,1.39399]。
19:11:45 CPU汇总成功，12组协议、逐题ID/图/问题/参考及分项配对重算一致。44/45/46，Overall W3/C-qmap/C-gate/Image-only均值±样本SD 60.8883±0.2511/60.5422±0.2842/59.8285±0.2204/60.5049±0.2827%。固定三种子逐题平均差、图像聚类配对bootstrap 5000次seed42未校正95% CI pp。动态Query效应在共享Gate下−0.6764 [−1.11131,−0.23480]，动态Gate下+0.3462 [−0.03718,0.72539]。交互W3−C-qmap−C-gate+Image-only逐种子+1.2622/+1.4859/+0.3195，46区间[−0.72880,1.30583]，三种子均值+1.0225 [0.46391,1.55972]。YN/Free/What/Where交互均值分别+0.6293 [−0.01080,1.27424]、+1.4146 [0.52393,2.30755]、+1.4521 [0.47071,2.41637]、+2.2005 [−0.40650,4.80848]。W3相对C-gate+1.0598 [0.63435,1.46866]，相对Image-only净+0.3834 [−0.05296,0.80362]。交互项不能作为净增益，固定种子区间不覆盖重训不确定性。

## 2026-12-27 22:56:05 w3_pathvqa_v18_private_seed44_answer90_stop10_lr3e4_5ep
08adf89，PathVQA W3 seed44/data42，地图5/11/17固定，保留17层原始Visual18，5/11层各加独立S8/Av10（3e-5/1e-4），总参数1,901,827，六组提示首批梯度均非零。90/10，读写3e-4，batch2修正累积16，五轮，epoch5无指令Validation greedy32 raw，训练10963.1571秒，峰值25185862144字节，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261227_194118_538745/pathvqa_v18_private_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json。
3790/6259 Overall 60.5528%，832图聚类95% CI [59.0118,62.0049]（2000次seed42），YN 91.8400，Free 29.3555，how/other/what/when/where/why 6.9767/7.1429/23.1947/0/77.9951/0，开放宏19.2182。TTFT均值0.057247s，TPOT 0.017227s，延迟均值0.104093s。
CPU核验同seed原W3（WG/20261221_115122_7160/w3）协议与题号、图、题面、参考及题型。图聚类配对bootstrap 5000次seed42，未校正95% CI，单位pp。独立三层减原版，Overall改对204改错242 −0.6071 [−1.33527,0.09703]，YN 59/96 −1.1840 [−1.96669,−0.39820]，Free 145/146 −0.0319 [−1.14614,1.12359]，Where 24/14 +2.4450 [−0.48900,5.39216]，What 120/128 −0.3140 [−1.58795,0.97555]。单seed净少38题，其中37题来自YN。
2026-12-27 23:23:27 +08 手动跳过第2项。08adf89，PathVQA W3 w3_pathvqa_v18_private_seed45_answer90_stop10_lr3e4_5ep，seed45/data42，5/11/17独立Visual18，1,901,827参数，五轮90/10读写3e-4。按用户决定SKIP_2，训练460/3075步停止，未进入验证，Overall与分项均无。w3_pathvqa_v18_private_seed46_answer90_stop10_lr3e4_5ep 未启动。两组状态均为skipped。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261227_194118_538745/pathvqa_v18_private_seed{45,46}/exit_status.txt。

## 2026-12-28 W3 删除 Visual18 三种子完成
PathVQA，data42，按原版 W3 仅移除 Block17 S8+Av10，减少18,432参数至1,846,531。三次首批均确认视觉提示参数移除、注入旁路、原生embedding保持。90/10，读写3e-4，batch2修正累积16，5轮，epoch5无指令Validation greedy32 raw。三组均exit 0，峰值21,793,113,600 bytes。根目录 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261227_194118_538745/，各为 pathvqa_c_no_visual_seed{44,45,46}/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json。启动日志44为08adf89，训练期间快进至d8631cb，44最终报告及45/46均记d8631cb。核对差异为新增可选triple17及记录，删除版路径不变。以下为832图聚类95% CI（2000次seed42），分项顺序YN/Free，how/other/what/when/where/why，开放宏。
- 02:17:04 w3_pathvqa_c_no_visual_seed44_answer90_stop10_lr3e4_5ep，训练9637.0719s，3782/6259=60.4250% [59.0093,61.8238]，91.8720/29.0683，10.0775/7.1429/23.0377/0/75.7946/0，19.3421。
- 05:10:28 w3_pathvqa_c_no_visual_seed45_answer90_stop10_lr3e4_5ep，训练9613.0119s，3799/6259=60.6966% [59.1945,62.1023]，92.0640/29.4193，10.0775/7.1429/23.3909/0/76.2836/0，19.4825。
- 08:02:49 w3_pathvqa_c_no_visual_seed46_answer90_stop10_lr3e4_5ep，训练9612.1568s，3809/6259=60.8564% [59.4017,62.2579]，92.4800/29.3235，12.4031/7.1429/23.4694/0/74.0831/4.7619，20.3101。
CPU同seed原版 W3（WG/20261221_115122_7160/w3、WG/20261223_111249_3868/w3_90_seed45及w3_90_seed46）对照，核对协议、ID/图/题面/参考/类型。以下均为原版减删除版，固定seed逐题平均后按图配对bootstrap 5000次seed42，未校正95% CI，单位pp。原版60.8883±0.2511，删除60.6593±0.2181（样本SD），差+0.2290 [−0.19022,0.62985]。原版改对/改错44为249/203 +0.73494 [0,1.43494]，45为229/220 +0.14379 [−0.54882,0.85277]，46为194/206 −0.19172 [−0.86888,0.45816]。YN +0.36267 [−0.06251,0.81855]，Free +0.09572 [−0.61103,0.74983]，What +0.10466 [−0.62849,0.829]，Where +0.08150 [−1.63009,1.87003]。同seed版本间对错翻转452/449/400；同版本换seed（44–45、44–46、45–46）原版464/449/433，删除469/409/430。原版三次全对且删除三次全错6题，反向4题。该描述比较不识别机制，图配对区间未涵盖重训不确定性。

## 2026-12-28 11:01:56 w3_pathvqa_triple17_seed44_answer90_stop10_lr3e4_5ep
d8631cb，PathVQA W3 seed44/data42，5轮90/10，读写3e-4，batch2修正累积16，epoch5无指令Validation greedy32 raw。相对5/11/17仅将三个独立Q/K头的地图特征来源统一为17/17/17，checkpoint确认layers=[17,17,17]、visual_prompt_layers=[17]，保留共享最终Value、动态门控、三路投影、分组写入，1,864,963参数。08:02:49接续，训练10046.3712s，峰值23077371904 bytes，exit 0，shutdown=0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/triple17_after_w3_controls_20261227_194118_538745/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json。
3821/6259 Overall 61.0481%，832图聚类95% CI [59.5840,62.3867]（2000次seed42），YN 92.6720、Free 29.5150，how/other/what/when/where/why 10.8527/7.1429/23.5086/7.6923/75.5501/4.7619，开放宏21.5847。TTFT均值0.055346s，TPOT 0.016188s，延迟均值0.101042s。
CPU核对同seed原版（WG/20261221_115122_7160/w3）及单头17（WG/w3_controls_20261225_093520_427819/pathvqa_single17_seed44）的协议、checkpoint和题号/图/题面/参考/类型。固定seed图聚类配对bootstrap 5000次seed42，未校正95% CI，单位pp。原版减三头17改对213改错206，+0.11184 [−0.52650,0.74814]。YN 76/65 +0.35200 [−0.35224,1.04604]；Free 137/141 −0.12763 [−1.18452,0.92310]；What 117/117 0 [−1.15565,1.18692]；Where 19/19 0 [−2.93399,2.92683]；How 1/5 −3.10078 [−7.63359,0.78125]。三头17减单头17为246/236，+0.15977 [−0.49841,0.81237]；原版减单头17为219/202，+0.27161 [−0.33421,0.86527]。单seed证据尚不足以确定不同层来源或增加读取头的独立优势。

## 2026-12-28 14:21:33 w3_pathvqa_read_7_15_23_seed44_answer90_stop10_lr3e4_5ep
473d60f，PathVQA W3 seed44/data42，90/10，读写3e-4，batch2修正累积16，5轮训练，epoch5无额外指令Validation greedy32 raw。相对原版仅将地图来源5/11/17换为7/15/23；checkpoint核实layers=[7,15,23]，visual_prompt_layers=[17]，三个独立头、共享最终Value、门控和写入不变，1,864,963参数。训练10167.463s，峰值23077115904 bytes，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261228_111929_564587/pathvqa_read_7_15_23_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json。
3762/6259 Overall 60.1054%，832图聚类95% CI [58.6851,61.5250]（2000次seed42），YN 92.0960，Free 28.2068，how/other/what/when/where/why 8.5271/7.1429/22.0173/0/75.7946/4.7619，开放宏19.7073。平均TTFT 0.060469s、TPOT 0.017559s、请求延迟0.109625s。
CPU核实原版（WG/20261221_115122_7160/w3）、三头17（WG/triple17_after_w3_controls_20261227_194118_538745）与本组同协议、同参数量，按题号/图/题面/参考/题型配对，图聚类bootstrap 5000次seed42，固定训练seed未校正95% CI，单位pp。5/11/17减7/15/23改对253改错187，+1.05448 [0.37702,1.72034]；YN 98/69 +0.92800 [0.16196,1.70258]；Free 155/118 +1.18060 [0.12650,2.26336]；What 134/96 +1.49137 [0.19637,2.79354]；Where 18/19 −0.24450 [−3.17073,2.67656]；How 2/3 −0.77519 [−4.06504,2.63158]。17/17/17减7/15/23改对257改错198，+0.94264 [0.23861,1.64265]。此结果支持seed44下存在取层敏感性，无法单独归因于DeepStack对齐或多层互补。

## 2026-12-28 17:22:25 w3_pathvqa_read_11_11_11_seed44_answer90_stop10_lr3e4_5ep
473d60f，PathVQA W3 seed44/data42，90/10，读写3e-4，batch2修正累积16，5轮训练，epoch5无额外指令Validation greedy32 raw。仅将三张地图的来源改成11/11/11，已核实checkpoint保留三路独立头、Visual18仅17层、写入6/8/6与系数0.5，1,864,963参数。训练10053.2183s，loss 0.94385924，峰值23076711424 bytes，单项exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261228_111929_564587/pathvqa_read_11_11_11_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json。
3822/6259 Overall 61.0641%，832图聚类95% CI [59.5494,62.4962]（2000次seed42），YN 92.6400、Free 29.5788，how/other/what/when/where/why 10.8527/7.1429/23.4694/0/76.7726/0，开放宏19.7063。平均TTFT 0.066625s、加权TPOT 0.016790s、请求延迟0.116815s。
CPU核对同seed原版、三头17与7/15/23的协议、checkpoint路径、题号/图/问题/参考/题型，按图配对bootstrap 5000次seed42，固定训练seed未校正95% CI，单位pp。原版减三头11改对225改错219，+0.09586 [−0.63454,0.80838]，YN净+12、Free −6、What +1、Where −5。三头17减三头11改对210改错211，−0.01598 [−0.68854,0.63716]。7/15/23减三头11改对204改错264，−0.95862 [−1.65689,−0.27493]。本次结果支持单一中层来源具有竞争力，跨层优势仍待验证。

## 2026-12-28 18:42:01 w3_pathvqa_T2-A_seed44_answer90_stop10_lr3e4_2ep
4e50430，PathVQA W3 seed44/data42，5/11/17，Visual18仅17层，单路64维，1,864,963参数。90/10，读写3e-4，batch2修正累积16，从冻结基座独立训练2轮共1230步，全部参数组预热37步后线性衰减，存1/2，仅epoch2无额外指令Validation greedy32 raw。训练4032.2414s，loss 1.18430994，峰值23076465664 bytes，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/short_after_w3_controls_20261228_111929_564587/T2-A/eval_validation_no_instruction/epoch_2/pathvqa_{summary,comparisons,predictions}.json。
3688/6259 Overall 58.9232%，832图聚类95% CI [57.4005,60.3316]（2000次seed42），YN 90.4960、Free 27.4410，how/other/what/when/where/why 7.7519/0/21.6248/0/73.1051/0，开放宏17.0803。平均TTFT 0.061069s、加权TPOT 0.016443s、请求延迟0.108106s。
CPU复核五轮W3（WG/20261221_115122_7160/w3）和T2-A的监督、种子、末轮检查点、解码及逐题身份。T2-A减五轮W3，图聚类配对bootstrap 5000次seed42，固定训练seed未校正95% CI，单位pp。Overall改对201改错341，−2.23678 [−2.96868,−1.48288]。YN 56/135 −2.52800 [−3.37336,−1.72240]，Free 145/206 −1.94639 [−3.19905,−0.70534]，What 125/173 −1.88383 [−3.23759,−0.46239]，Where 18/28 −2.44499 [−5.63725,0.97324]。当前64维标准两轮落后五轮，其他短训练方案待比较。

## 2026-12-28 20:02:17 w3_pathvqa_T2-B_seed44_answer90_stop10_lr3e4_2ep
4e50430，PathVQA W3 seed44/data42，5/11/17，Visual18仅17层，单路64维，1,864,963参数。90/10，读写3e-4，batch2修正累积16，独立训练2轮1230步。相对T2-A只改动态分支调度，预热93步、保持至796步、再线性衰减434步，静态分支沿用37步预热后线性衰减。存1/2，仅epoch2无额外指令Validation greedy32 raw。训练4034.9349s，loss 1.16360999，峰值23076465664 bytes，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/short_after_w3_controls_20261228_111929_564587/T2-B/eval_validation_no_instruction/epoch_2/pathvqa_{summary,comparisons,predictions}.json。
3700/6259 Overall 59.1149%，832图聚类95% CI [57.6318,60.4870]（2000次seed42），YN 91.0080、Free 27.3133，how/other/what/when/where/why 8.5271/7.1429/21.5071/0/72.3716/0，开放宏18.2581。平均TTFT 0.064377s、加权TPOT 0.017065s、请求延迟0.113056s。
CPU核对T2-A、T2-B、五轮W3（WG/20261221_115122_7160/w3）的种子、监督、末轮检查点、解码及逐题身份。按图配对bootstrap 5000次seed42，固定训练seed未校正95% CI，单位pp。T2-B减T2-A改对182改错170，+0.19172 [−0.41308,0.80583]。YN 71/55 +0.51200 [−0.19287,1.21912]，Free 111/115 −0.12763 [−1.11974,0.84915]，What 92/95 −0.11774 [−1.23797,0.98405]，Where 16/19 −0.73350 [−3.64964,2.18978]。
T2-B减五轮W3改对192改错320，−2.04506 [−2.78774,−1.33240]。YN 68/131 −2.01600 [−2.88340,−1.16744]，Free 124/189 −2.07403 [−3.23369,−0.91335]，What 103/154 −2.00157 [−3.29173,−0.71752]，Where 18/31 −3.17848 [−6.60147,0.24390]。B相对A净追回五轮差距的12/140（8.57%），两轮调度的独立收益仍不确定。

## 2026-12-28 21:55:43 w3_pathvqa_T3-A_seed44_answer90_stop10_lr3e4_3ep
4e50430，PathVQA W3 seed44/data42，5/11/17，Visual18仅17层，单路64维，1,864,963参数。90/10，读写3e-4，batch2修正累积16，从冻结基座独立训练3轮1845步，全组预热56步后线性衰减。存1/2/3，仅epoch3无额外指令Validation greedy32 raw。训练6060.0431s，loss 1.06773976，峰值23076465664 bytes，exit 0。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/short_after_w3_controls_20261228_111929_564587/T3-A/eval_validation_no_instruction/epoch_3/pathvqa_{summary,comparisons,predictions}.json。
3726/6259 Overall 59.5303%，832图聚类95% CI [57.9913,60.9932]（2000次seed42），YN 91.3600、Free 27.7920，how/other/what/when/where/why 12.4031/7.1429/22.0565/0/71.3936/0，开放宏18.8327。平均TTFT 0.061231s、加权TPOT 0.016669s、请求延迟0.107975s。
CPU核对T2-A、T2-B、T3-A、五轮W3（WG/20261221_115122_7160/w3）的种子、监督、末轮检查点、解码及逐题身份。按图配对bootstrap 5000次seed42，固定训练seed未校正95% CI，单位pp。T3-A减五轮W3改对183改错285，−1.62965 [−2.32643,−0.90229]。YN 64/116 −1.66400 [−2.51325,−0.86231]，Free 119/169 −1.59541 [−2.77535,−0.47296]，What 97/134 −1.45212 [−2.68382,−0.25126]，Where 16/33 −4.15648 [−7.35294,−0.73529]。T3-A减T2-A改对246改错208，+0.60713 [−0.06425,1.27370]。T3-A减T2-B改对241改错215，+0.41540 [−0.24556,1.10072]。

## 2026-12-28 22:15:37 w3_pathvqa_T3-B_seed44_answer90_stop10_lr3e4_3ep（用户提前停止）
4e50430，PathVQA W3 seed44/data42，单路64维，90/10、读写3e-4，batch2修正累积16。相对T3-A，动态分支预热93步、保持至816步、线性衰减1029步，静态分支同T3-A。22:15:19 按指令写入本队列 STOP，训练日志在360/1845步记录 [D_STOP]，退出码130，最后一个日志区间loss 1.145。未完成首轮，无检查点、验证或Overall及分项成绩，排除于选参比较。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/short_after_w3_controls_20261228_111929_564587/T3-B/{train.log,v1_diagnostics.jsonl,exit_status.txt}。

## 2026-12-29 H5 单路投影宽度对照（128 → 32 → 512）
PathVQA W3 seed44/data42，固定5/11/17、Visual18仅17层、P20写入6/8/6与系数0.5、问题宽度128、90/10、AdamW读写3e-4、batch2修正累积16、五轮线性3%预热，存3/4/5。改变三路视觉投影宽度及对应写入头输入宽度，匹配公共初始通道。以下三组均exit 0，仅epoch5无额外指令Validation raw greedy32，6259题/832图，Overall图聚类95% CI 2000次seed42。复用64维原版6f892c7（WG/20261221_115122_7160/w3）3828题61.1599%，YN 93.0240、Free 29.3874。CPU核对四组检查点层号/宽度/写入配置、训练种子、优化器、监督、评估路径、解码及按题号/图/题面/参考/类型逐题配对。以下差值为各宽度减64维，按图配对bootstrap 5000次seed42，单位pp，固定训练seed且未校正多重比较。

### 01:21:21 w3_pathvqa_h5_128_seed44_answer90_stop10_lr3e4_5ep
18dceea，3×128维，2,848,003参数，训练10094.3367s，平均loss 0.95975996，峰值23099898880 bytes。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261228_222007_585348/pathvqa_h5_128_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json。
3773/6259 Overall 60.2812% [58.7335,61.6962]，YN 91.9680、Free 28.6854，how/other/what/when/where/why 10.0775/7.1429/22.4097/0/76.7726/0，开放宏19.4004。平均TTFT/加权TPOT/平均请求延迟 0.063424/0.016503/0.112995s。改对215改错270，−0.87873 [−1.67371,−0.11245]。YN 72/105 −1.05600 [−1.90963,−0.22550]，Free 143/165 −0.70198 [−1.93495,0.54965]，What 116/144 −1.09890 [−2.47410,0.27680]，Where 24/19 +1.22249 [−1.95122,4.41176]。

### 04:22:21 w3_pathvqa_h5_32_seed44_answer90_stop10_lr3e4_5ep
18dceea，3×32维，1,373,443参数，训练10091.8835s，平均loss 0.96718332，峰值23067430912 bytes。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261228_222007_585348/pathvqa_h5_32_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json。
3767/6259 Overall 60.1853% [58.6976,61.5848]，YN 91.5840、Free 28.8768，how/other/what/when/where/why 7.7519/7.1429/22.8807/7.6923/75.7946/0，开放宏20.2104。平均TTFT/加权TPOT/平均请求延迟 0.062053/0.016631/0.111317s。改对201改错262，−0.97460 [−1.64830,−0.28342]。YN 62/107 −1.44000 [−2.23932,−0.62592]，Free 139/155 −0.51053 [−1.61390,0.62112]，What 116/132 −0.62794 [−1.85403,0.58641]，Where 22/21 +0.24450 [−2.92683,3.42298]。

### 07:22:44 w3_pathvqa_h5_512_seed44_answer90_stop10_lr3e4_5ep
8925bc5，3×512维，8,746,243参数，训练10065.8172s，平均loss 0.93676789，峰值23215973888 bytes。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261229_042221_586075/pathvqa_h5_512_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json。
3792/6259 Overall 60.5848% [59.0664,62.0472]，YN 91.4880、Free 29.7703，how/other/what/when/where/why 9.3023/7.1429/23.5871/7.6923/77.5061/4.7619，开放宏21.6654。平均TTFT/加权TPOT/平均请求延迟 0.061605/0.016751/0.109897s。改对212改错248，−0.57517 [−1.23633,0.09477]。YN 55/103 −1.53600 [−2.31438,−0.77813]，Free 157/145 +0.38290 [−0.68230,1.44080]，What 126/124 +0.07849 [−1.12928,1.30252]，Where 27/19 +1.95599 [−1.22249,5.14706]。YN参考yes净−37，no净−11。

四组按32/64/128/512排序，第五轮训练日志分段loss均值0.73543/0.71827/0.73133/0.68778，最后10个区间均值0.70303/0.69540/0.70678/0.66264。第0步offset/P20 RMS比0.005718/0.008465/0.012861/0.025316，第五轮31个诊断点均值0.3841/0.4556/0.4066/0.4532。512维末轮训练拟合改善，未观察到验证总分随宽度单调提升。配置共用学习率，初始化输出幅度随宽度变化，单seed结果不足以判定全局最优或过拟合。

## 2026-12-29 12:20 H1 · w3_pathvqa_h1_1e-4_seed44_answer90_stop10_lr1e4_5ep
PathVQA W3 seed44/data42，提交 e4c871e。相对 WG/20261221_115122_7160/w3 的 3e-4，仅同步降低 value_projection 和 prefix_output 至 1e-4。5/11/17、单路64维、Visual18仅17层、P20 6/8/6、1,864,963参数、90/10、AdamW 线性预热3%、batch2累积16，5轮存3/4/5。训练3075步，10105.8353s，日志平均loss 1.042，峰值23076465664 bytes。仅末轮无指令 Validation greedy32 raw，6259题均成功。
3745/6259 Overall 59.8338%（832图聚类95% CI [58.3658,61.2833]，2000次seed42），YN 91.8080、Free 27.9515，how/other/what/when/where/why 7.7519/7.1429/22.6452/0/70.4156/0，开放宏17.9926。均值TTFT/加权TPOT/均值请求耗时 0.063723/0.016708/0.111880s。
逐题核对题号、图、题面、参考和类型。相对3e-4改对211改错294，净−83题，按图配对bootstrap 5000次seed42，差值和95%区间单位pp。Overall −1.32609 [−2.07309,−0.55724]，YN 77/115 −1.21600 [−2.04938,−0.38481]，Free 134/179 −1.43586 [−2.58757,−0.22200]，What 114/136 −0.86342 [−2.10452,0.43192]，Where 18/39 −5.13447 [−8.64205,−1.64677]。固定训练seed，分项为探索性分析。
输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261229_091900_603110/pathvqa_h1_1e-4_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json

## 2026-12-29 15:21 H1 · w3_pathvqa_h1_2e-4_seed44_answer90_stop10_lr2e4_5ep
PathVQA W3 seed44/data42，提交 e4c871e。对照 WG/20261221_115122_7160/w3 的 3e-4，仅将 value_projection 和 prefix_output 同步调为 2e-4。5/11/17、单路64维、Visual18仅17层、P20 6/8/6、90/10、AdamW 线性调度预热3%、batch2累积16，5轮存3/4/5。训练3075步，10115.4524s，日志平均loss 0.9623，峰值23076465664 bytes。仅末轮无指令 Validation greedy32 raw，6259题均成功。
3751/6259 Overall 59.9297%（832图聚类95% CI [58.5431,61.3371]，2000次seed42），YN 92.0320、Free 27.9196，how/other/what/when/where/why 12.4031/7.1429/21.8995/0/73.3496/0，开放宏19.1325。均值TTFT/加权TPOT/均值请求耗时 0.057908/0.016622/0.105324s。
逐题核对题号、图、题面、参考和类型。相对3e-4改对183改错260，净−77题，按图配对bootstrap 5000次seed42，差值和95%区间单位pp。Overall −1.23023 [−1.90859,−0.50773]，YN 66/97 −0.99200 [−1.83581,−0.16228]，Free 117/163 −1.46777 [−2.55004,−0.32131]，What 93/134 −1.60911 [−2.84363,−0.33745]，Where 18/27 −2.20049 [−5.44066,1.00263]。固定训练seed，分项为探索性分析。
输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261229_091900_603110/pathvqa_h1_2e-4_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json

## 2026-12-29 M3 · pathvqa_semantic_audit_300
PathVQA Validation，训练 seed44，Python random.Random(42).sample 从原顺序 3134 开放题抽取同一批 300 题、249 图，What/Where/How/When/Why/Other 240/46/8/3/2/1。固定原始无指令 greedy32 raw 预测，核对全部 6259 题身份、图像、题面、参考和类型。控制变量为计分方式。W3、C-qmap、Image-only、CoCoOp、LoRA-r2 的检查点轮次依次为 5/5/5/3/5。全验证原 EM Overall 61.1599/60.7925/60.8084/59.6261/61.1120%，Free 29.3874/29.2278/29.5469/28.3025/30.6956%。本次仅评开放题样本，无新增全量 Overall。
五组样本 EM 正确数 86/86/87/84/88，去首冠词 86/87/88/85/89。两位 GPT-6 Luna medium 独立乱序文本盲审，第三位同型号复核分歧，三票不同记 D。保留 EM 正确，仅新增 A 等价，B/C/D 不计分。五组补分 7/9/8/8/5，补分后正确 93/95/95/92/93，样本得分 31.00/31.67/31.67/30.67/31.00%。按图配对 bootstrap 5000 次 seed42，W3 对 C-qmap 补分增幅差 −0.6667pp [−2.0270,0.6515]。事后排除两题参考 “this” 的补分，分母仍为300，补分 5/7/6/6/4。
1500 条预测按同题同答去重为 768 条，双评四分类一致 718，κ 0.885985，120/120 EM 阳性均判 A。50 条分歧中 4 条三方不同。20 条去重后的原错答获 A，共 12 题映射 37 次补分。文本判决有同模型宽判风险，仅作探索。全部来源见本地 pathvqa_semantic_audit_300/sample.json 的 meta，报告 report.md、盲审 protocol.md、逐题 audit.csv、各题型与区间 summary.json、原票 votes{1,2,3}.json 均在同目录。

## 2026-12-29 18:21 H1 · w3_pathvqa_h1_5e-4_seed44_answer90_stop10_lr5e4_5ep
PathVQA W3 seed44/data42，提交 e4c871e。相对 WG/20261221_115122_7160/w3 的 3e-4，仅将 value_projection 和 prefix_output 同步调至 5e-4。5/11/17、单路64维、Visual18仅17层、P20 6/8/6、90/10、AdamW 线性调度预热3%、batch2累积16，5轮存3/4/5。训练3075步，10110.2694s，日志平均loss 0.972，峰值23076465664 bytes。五轮分段日志loss均值1.38397/1.02271/0.91152/0.81879/0.73527，原版为1.31897/0.98214/0.88140/0.79910/0.71827。仅末轮无指令 Validation greedy32 raw，6259题均成功。
3813/6259 Overall 60.9203%（832图聚类95% CI [59.4146,62.4171]，2000次seed42），YN 92.0960、Free 29.8341，how/other/what/when/where/why 9.3023/7.1429/23.7834/0/77.0171/4.7619，开放宏20.3346。均值TTFT/加权TPOT/均值请求耗时 0.058513/0.017711/0.106884s。
逐题核对题号、图、题面、参考和类型。相对3e-4改对221改错236，净−15题，按图配对bootstrap 5000次seed42，差值和95%区间单位pp。Overall −0.23965 [−0.97724,0.48488]，YN 75/104 −0.92800 [−1.76228,−0.09600]，Free 146/132 +0.44671 [−0.67573,1.59716]，What 118/111 +0.27473 [−0.97781,1.55707]，Where 24/18 +1.46699 [−1.52294,4.58965]。固定训练seed，分项为探索性分析。
输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261229_091900_603110/pathvqa_h1_5e-4_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json
H1 队列 18:21:54 +08 exit_code=0，shutdown=0。1e-4/2e-4/3e-4/5e-4 分别答对 3745/3751/3828/3813 题，按第04项末轮验证 Overall 规则保留 PathVQA 3e-4。

## 2026-12-29 23:15:48 H4 · w3_pathvqa_h4_64_seed44_answer90_stop10_lr3e4_5ep
PathVQA W3 seed44/data42，c0f0eba，exit 0。相对 WG/20261221_115122_7160/w3 将问题摘要128降至64维，Query输入和Gate随之调整，空间Q/K保持128，5/11/17、单路投影64、Visual18仅17层、P20 6/8/6 λ=0.5、90/10、AdamW读写3e-4、线性调度3%预热、batch2修正累积16、5轮存3/4/5。1,663,555参数，3075步，训练10069.9759s，平均loss 0.973，分轮日志loss均值1.33433/1.02910/0.92355/0.83696/0.75170，峰值23074224128 bytes。
仅末轮无指令 Validation greedy32 raw，6259题均成功。3808/6259 Overall 60.8404%（832图聚类95% CI [59.4259,62.2863]，2000次seed42），YN 92.3200、Free 29.4512，how/other/what/when/where/why 11.6279/7.1429/23.1162/0/77.7506/0，开放宏19.9396。均值TTFT/加权TPOT/均值请求耗时 0.059128/0.016461/0.106122s。
核对题号、图、题面、参考和类型。相对128维改对230改错250，净−20题，按图配对bootstrap 5000次seed42，差值和95%区间单位pp。Overall −0.31954 [−1.07324,0.44911]，YN 71/93 −0.70400 [−1.51516,0.09709]，Free 159/157 +0.06382 [−1.19723,1.36344]，What 127/137 −0.39246 [−1.80748,1.02284]，Where 26/17 +2.20049 [−0.95012,5.35736]。单seed探索。
输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261229_201543_621108/pathvqa_h4_64_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json

## 2026-12-30 H4、H2 剩余三组 · PathVQA W3 seed44/data42
提交 c0f0eba，队列 08:17:48 +08 正常完成，三组均 exit 0，shutdown=0。以 WG/20261221_115122_7160/w3 原版问题摘要128、P20（6/8/6）3828/6259 为参照，每次独立改变一项。空间Q/K 128，5/11/17、单路投影64、Visual18仅17层、λ=0.5、90/10、AdamW读写3e-4、线性调度3%预热、batch2修正累积16、5轮存3/4/5。仅末轮无指令 Validation raw greedy32，均6259题成功。逐题核对图、题号、题面、参考和类型。各组Overall 95%区间按832图聚类2000次seed42，差值为新组减原版，改对/改错、pp及按图配对bootstrap 5000次seed42未校正95%区间。单训练seed。输出根目录 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261229_201543_621108/，各子目录下 eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json。

### 02:15:54 w3_pathvqa_h4_256_seed44_answer90_stop10_lr3e4_5ep
pathvqa_h4_256_seed44/，问题摘要256维及对应Query、Gate输入，P20。2,292,355参数，训练10061.3477s，峰值23083961344 bytes，平均loss 0.9583，分轮日志均值1.33637/1.01258/0.90357/0.81665/0.73301。
3766/6259 Overall 60.1694% [58.7303,61.6383]，YN 91.8080、Free 28.6216，how/other/what/when/where/why 12.4031/7.1429/22.5667/0/74.5721/0，开放宏19.4475。平均TTFT/加权TPOT/平均请求耗时 0.060061/0.017194/0.107517s。
Overall 185/247 −0.99057 [−1.65206,−0.30561]，YN 62/100 −1.21600 [−2.03064,−0.39405]，Free 123/147 −0.76579 [−1.84432,0.29849]，What 101/125 −0.94192 [−2.20566,0.27134]，Where 16/20 −0.97800 [−3.75940,1.89221]。yes −12、no −26。

### 05:15:16 w3_pathvqa_h2_p10_seed44_answer90_stop10_lr3e4_5ep
pathvqa_h2_p10_seed44/，问题摘要128维、P10（3/4/3）。1,839,363参数，训练10014.2926s，峰值22988798976 bytes，平均loss 0.9744，分轮日志均值1.35210/1.02724/0.92044/0.83108/0.75265。
3753/6259 Overall 59.9617% [58.4886,61.4290]，YN 90.8160、Free 29.1959，how/other/what/when/where/why 7.7519/7.1429/23.3516/7.6923/75.3056/0，开放宏20.2074。平均TTFT/加权TPOT/平均请求耗时 0.061445/0.016714/0.108650s。
Overall 211/286 −1.19827 [−2.00561,−0.38653]，YN 55/124 −2.20800 [−3.04392,−1.40918]，Free 156/162 −0.19145 [−1.46363,1.14913]，What 135/139 −0.15699 [−1.62795,1.33178]，Where 19/20 −0.24450 [−3.23347,2.71605]。yes −39、no −30。

### 08:17:48 w3_pathvqa_h2_p30_seed44_answer90_stop10_lr3e4_5ep
pathvqa_h2_p30_seed44/，问题摘要128维、P30（9/12/9）。1,890,563参数，训练10231.1291s，峰值23182102528 bytes，平均loss 0.9359，分轮日志均值1.30824/0.99708/0.88569/0.79372/0.70558。
3847/6259 Overall 61.4635% [59.9842,62.8352]，YN 93.4720、Free 29.5469，how/other/what/when/where/why 11.6279/7.1429/23.1947/0/77.9951/0，开放宏19.9934。平均TTFT/加权TPOT/平均请求耗时 0.057159/0.016300/0.103641s。
Overall 209/190 +0.30356 [−0.36915,0.97945]，YN 73/59 +0.44800 [−0.25869,1.16957]，Free 136/131 +0.15954 [−0.91716,1.24922]，What 100/108 −0.31397 [−1.46885,0.84178]，Where 31/21 +2.44499 [−0.97567,5.82550]。yes −1、no +15、how +5、when −1、why −1、other 0。按04规则 H4 入选128维，H2 入选P30，跨种子增益待验证。

## 2026-12-30 12:23:52 H2 · w3_pathvqa_h2_p40_seed44_answer90_stop10_lr3e4_5ep
PathVQA W3 seed44/data42，ae1f943，exit 0。相对 P30（9/12/9）增加至 P40（12/16/12），保留组内共有位置初值，从冻结基座独立训练。问题摘要与空间Q/K 128，5/11/17、单路投影64、Visual18仅17层、λ=0.5、90/10、AdamW读写3e-4、线性调度3%预热、batch2修正累积16，5轮存3/4/5。1,916,163参数，训练10381.9795s，峰值23444278784 bytes，平均loss 0.924，分轮日志均值1.36368/0.97205/0.85961/0.76625/0.67071。
仅末轮无指令 Validation raw greedy32，6259题均成功。3840/6259 Overall 61.3517%（832图聚类95% CI [59.8672,62.7221]，2000次seed42），YN 93.2800、Free 29.5150，how/other/what/when/where/why 10.0775/7.1429/23.3516/7.6923/76.7726/4.7619，开放宏21.6331。平均TTFT/加权TPOT/平均请求耗时 0.065191/0.017619/0.115828s。
核对题号、图、题面、参考和类型。相对P30改对/改错、差值pp及按图配对bootstrap 5000次seed42未校正95%区间。Overall 199/206 −0.11184 [−0.82048,0.58259]，YN 64/70 −0.19200 [−0.95609,0.54647]，Free 135/136 −0.03191 [−1.21010,1.12468]，What 113/109 +0.15699 [−1.10195,1.36404]，Where 19/24 −1.22249 [−4.42288,1.96597]。yes −5、no −1。相对P20改对216改错204，+0.19172pp [−0.46040,0.84204]。单seed探索。
输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261230_091733_642498/pathvqa_h2_p40_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json

## 2026-12-30 15:30:57 H2 · w3_pathvqa_h2_p50_seed44_answer90_stop10_lr3e4_5ep
PathVQA W3 seed44/data42，ae1f943，队列 exit 0，shutdown=0。文本提示扩至 P50（15/20/15），保留组内共有位置初值，从冻结基座独立训练。问题摘要与空间Q/K 128，5/11/17、单路投影64、Visual18仅17层、λ=0.5、AdamW读写3e-4、90/10、线性调度3%预热、batch2修正累积16、5轮存3/4/5。1,941,763参数，训练10497.1003s，峰值23561543168 bytes，平均loss 0.924，分轮日志均值1.32109/0.98837/0.87314/0.77270/0.67565。
仅末轮无指令 Validation raw greedy32，6259题均成功。3811/6259 Overall 60.8883%（832图聚类95% CI [59.3999,62.3410]，2000次seed42），YN 92.7680、Free 29.1002，how/other/what/when/where/why 11.6279/14.2857/22.9984/7.6923/75.0611/4.7619，开放宏22.7379。平均TTFT/加权TPOT/平均请求耗时 0.058879/0.016458/0.104994s。
逐题核对图、题号、题面、参考和类型。下列为P50相对各组改对/改错、差值pp及按图配对bootstrap 5000次seed42未校正95%区间。对P40 Overall 191/220 −0.46333 [−1.13636,0.25116]，YN 60/76 −0.51200 [−1.25416,0.25253]，Free 131/144 −0.41481 [−1.53908,0.74265]，What 108/117 −0.35322 [−1.61975,0.93459]，Where 17/24 −1.71149 [−4.73690,1.45640]。yes −9、no −7。
对P30 Overall 208/244 −0.57517 [−1.30970,0.20593]，YN 60/82 −0.70400 [−1.47818,0.06319]，Free 148/162 −0.44671 [−1.66827,0.82700]，What 122/127 −0.19623 [−1.54174,1.17655]，Where 19/31 −2.93399 [−6.21891,0.50003]。yes −14、no −8。对P20 Overall 220/237 −0.27161 [−1.00428,0.47923]。按04末轮验证规则五档中P30入选。当前单seed观察到回落，跨seed稳定性待验证。
输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261230_091733_642498/pathvqa_h2_p50_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json

## 2026-12-30 21:24:13 H3 · w3_pathvqa_h3_v9_seed44_answer90_stop10_lr3e4_5ep
PathVQA W3 seed44/data42，fbbe80e，Visual9 子任务 exit 0。相对 WG/20261221_115122_7160/w3，第17层视觉提示由8+10减至4+5，保留各组前部初值及3e-5/1e-4学习率。P20 6/8/6 λ=0.5、问题摘要和空间Q/K 128、5/11/17、单路投影64、90/10、AdamW读写3e-4、batch2修正累积16、五轮线性预热3%、存3/4/5。1,855,747参数，训练10098.6478s，峰值23076040704 bytes，平均loss 0.9665，分轮日志均值1.33050/1.02645/0.91819/0.82689/0.74132。
仅末轮无指令 Validation raw greedy32，6259题均成功。3767/6259 Overall 60.1853%（832图聚类95% CI [58.7128,61.5482]，2000次seed42），YN 92.1600、Free 28.3025，how/other/what/when/where/why 9.3023/7.1429/22.0565/0/76.0391/4.7619，开放宏19.8838。平均TTFT/加权TPOT/平均请求耗时 0.059452/0.016503/0.106427s。
逐题核对图、题号、题面、参考和类型。相对Visual18改对/改错、差值pp及按图配对bootstrap 5000次seed42未校正95%区间。Overall 214/275 −0.97460 [−1.70512,−0.22585]，YN 70/97 −0.86400 [−1.68527,−0.09633]，Free 144/178 −1.08488 [−2.30140,0.12877]，What 117/154 −1.45212 [−2.80190,−0.12189]，Where 24/22 +0.48900 [−2.68949,3.75015]。单seed探索。
输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261230_182337_657365/pathvqa_h3_v9_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json

## 2026-12-31 00:25:13 H3 · w3_pathvqa_h3_v36_seed44_answer90_stop10_lr3e4_5ep
PathVQA W3 seed44/data42，fbbe80e，队列 exit 0，shutdown=0。相对 WG/20261221_115122_7160/w3，第17层视觉提示由8+10扩至16+20，保留共有位置初值，新增位置独立初始化，学习率3e-5/1e-4。P20 6/8/6 λ=0.5、问题摘要和空间Q/K 128、5/11/17、单路投影64、90/10、AdamW读写3e-4、batch2修正累积16、五轮线性预热3%、存3/4/5。1,883,395参数，训练10071.0739s，峰值23077315584 bytes，平均loss 0.9756，分轮日志均值1.32433/1.02410/0.92440/0.84663/0.76879。
仅末轮无指令 Validation raw greedy32，6259题均成功。3768/6259 Overall 60.2013%（832图聚类95% CI [58.7163,61.6088]，2000次seed42），YN 91.8080、Free 28.6854，how/other/what/when/where/why 7.7519/7.1429/22.8807/0/74.3276/4.7619，开放宏19.4775。平均TTFT/加权TPOT/平均请求耗时 0.063592/0.017867/0.114608s。
逐题核对图、题号、题面、参考和类型。相对Visual18改对/改错、差值pp及按图配对bootstrap 5000次seed42未校正95%区间。Overall 200/260 −0.95862 [−1.66612,−0.25511]，YN 67/105 −1.21600 [−2.01693,−0.41440]，Free 133/155 −0.70198 [−1.77891,0.46658]，What 113/129 −0.62794 [−1.87028,0.68704]，Where 18/23 −1.22249 [−4.28212,1.85196]。固定P20、单seed初筛，按04保留Visual18。核对 WG/w3_controls_20261229_201543_621108/pathvqa_h2_p30_seed44 的3/4/5轮权重及配置均为P30+Visual18，末轮61.4635%，可复用。
输出 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261230_182337_657365/pathvqa_h3_v36_seed44/eval_validation_no_instruction/epoch_5/pathvqa_{summary,comparisons,predictions}.json

## 2026-12-31 PathVQA · p30_confirm 前四组 · 13a5fb6

队列目录 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/w3_controls_20261231_003550_668004，shutdown=0。W3 固定 5/11/17，问题摘要128，单路64，Visual18，λ=0.5，90/10，读写3e-4，AdamW 五轮线性预热3%，batch2修正累积16，data42。P30 9/12/9 对照 P20 6/8/6。
- w3_pathvqa_h2_p30_seed45_answer90_stop10_lr3e4_5ep，1890563 参数，训练 10275.6282s，loss 0.9400331211865433，峰值 23182102528 bytes，exit 0。
- w3_pathvqa_h2_p30_seed46_answer90_stop10_lr3e4_5ep，1890563 参数，训练 10246.1331s，loss 0.9529250800900343，峰值 23182102528 bytes，exit 0。

选轮实验 select_p30、select_p20。每个 seed 的第 3、4 轮均补跑，结果位于队列下 select_{p30,p20}/seed{44,45,46}/epoch_{3,4}/pathvqa_{summary,comparisons,predictions}.json。第 5 轮位于各训练目录的 eval_validation_no_instruction/epoch_5/ 同名文件。新训练目录为队列下 pathvqa_h2_p30_seed{45,46}，复用 WG/w3_controls_20261229_201543_621108/pathvqa_h2_p30_seed44、WG/20261221_115122_7160/w3、WG/20261223_111249_3868/w3_90_seed{45,46}。核实每项无指令 Validation raw greedy32，6259题全部成功，逐题核对图、题号、问答和类型。各行CI为按图聚类95%区间，时间单位秒。

| W3 | seed | epoch | 正确 | Overall | YN | Free | how | other | what | when | where | why | 开放宏 | CI低 | CI高 | TTFT均值 | 加权TPOT | 请求均值 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P30 | 44 | 3 | 3724 | 59.4983 | 91.744 | 27.3452 | 10.0775 | 7.1429 | 21.7033 | 0 | 70.9046 | 0 | 18.3047 | 58.0693 | 60.8904 | 0.064207 | 0.016547 | 0.1115 |
| P30 | 44 | 4 | 3780 | 60.393 | 92.992 | 27.8877 | 10.8527 | 7.1429 | 22.3705 | 0 | 70.6601 | 0 | 18.5044 | 58.9694 | 61.7126 | 0.065567 | 0.016552 | 0.114732 |
| P30 | 44 | 5 | 3847 | 61.4635 | 93.472 | 29.5469 | 11.6279 | 7.1429 | 23.1947 | 0 | 77.9951 | 0 | 19.9934 | 59.9842 | 62.8352 | 0.057159 | 0.0163 | 0.103641 |
| P30 | 45 | 3 | 3682 | 58.8273 | 90.464 | 27.2814 | 8.5271 | 7.1429 | 21.5463 | 0 | 71.6381 | 4.7619 | 18.936 | 57.3207 | 60.2301 | 0.067785 | 0.016608 | 0.117755 |
| P30 | 45 | 4 | 3713 | 59.3226 | 91.424 | 27.3133 | 8.5271 | 7.1429 | 21.9388 | 7.6923 | 69.4377 | 0 | 19.1231 | 57.8977 | 60.7177 | 0.055349 | 0.015994 | 0.099021 |
| P30 | 45 | 5 | 3769 | 60.2173 | 91.648 | 28.8768 | 11.6279 | 7.1429 | 22.5667 | 7.6923 | 76.5281 | 0 | 20.9263 | 58.8009 | 61.6351 | 0.065317 | 0.016583 | 0.113661 |
| P30 | 46 | 3 | 3675 | 58.7154 | 91.36 | 26.1646 | 8.5271 | 7.1429 | 20.3689 | 0 | 70.6601 | 0 | 17.7832 | 57.2893 | 60.1545 | 0.057146 | 0.017029 | 0.101886 |
| P30 | 46 | 4 | 3706 | 59.2107 | 92.192 | 26.3242 | 7.7519 | 7.1429 | 21.1146 | 0 | 67.4817 | 0 | 17.2485 | 57.7145 | 60.6254 | 0.057197 | 0.016726 | 0.102793 |
| P30 | 46 | 5 | 3748 | 59.8818 | 92.192 | 27.6643 | 9.3023 | 7.1429 | 21.6641 | 0 | 73.8386 | 0 | 18.658 | 58.3478 | 61.3343 | 0.062008 | 0.016484 | 0.110164 |
| P20 | 44 | 3 | 3734 | 59.6581 | 91.616 | 27.792 | 7.7519 | 7.1429 | 22.0565 | 0 | 72.6161 | 4.7619 | 19.0549 | 58.1512 | 61.1621 | 0.057013 | 0.016788 | 0.103086 |
| P20 | 44 | 4 | 3765 | 60.1534 | 92.224 | 28.1749 | 9.3023 | 7.1429 | 22.763 | 0 | 70.6601 | 4.7619 | 19.105 | 58.6667 | 61.5473 | 0.062974 | 0.018073 | 0.114382 |
| P20 | 44 | 5 | 3828 | 61.1599 | 93.024 | 29.3874 | 7.7519 | 7.1429 | 23.5086 | 7.6923 | 75.5501 | 4.7619 | 21.0679 | 59.6886 | 62.5743 | 0.109637 | 0.022415 | 0.204262 |
| P20 | 45 | 3 | 3669 | 58.6196 | 90.848 | 26.4837 | 7.7519 | 7.1429 | 20.6829 | 0 | 71.1491 | 4.7619 | 18.5815 | 57.1132 | 60.0939 | 0.064705 | 0.016409 | 0.111861 |
| P20 | 45 | 4 | 3715 | 59.3545 | 91.648 | 27.1538 | 9.3023 | 7.1429 | 21.4286 | 0 | 71.1491 | 4.7619 | 18.9641 | 57.9006 | 60.7168 | 0.058751 | 0.018066 | 0.107464 |
| P20 | 45 | 5 | 3808 | 60.8404 | 92.064 | 29.7064 | 10.0775 | 7.1429 | 23.6656 | 7.6923 | 76.2836 | 4.7619 | 21.604 | 59.3655 | 62.2847 | 0.049468 | 0.018418 | 0.099658 |
| P20 | 46 | 3 | 3680 | 58.7953 | 91.2 | 26.4837 | 8.5271 | 0 | 20.2119 | 0 | 74.0831 | 4.7619 | 17.9307 | 57.2979 | 60.1798 | 0.062537 | 0.016556 | 0.109016 |
| P20 | 46 | 4 | 3732 | 59.6261 | 92.32 | 27.0262 | 10.8527 | 7.1429 | 21.7425 | 0 | 67.7262 | 4.7619 | 18.7044 | 58.1823 | 60.9919 | 0.056791 | 0.016703 | 0.103263 |
| P20 | 46 | 5 | 3797 | 60.6646 | 92.416 | 29.0045 | 11.6279 | 7.1429 | 23.0377 | 0 | 74.5721 | 4.7619 | 20.1904 | 59.1501 | 62.0847 | 0.049107 | 0.016842 | 0.093957 |

按04两种长度三个种子均选第5轮。P30 60.5208±0.8334%，P20 60.8883±0.2511%（样本标准差）。P30 相对 P20 按 seed 44/45/46 的改对/改错、判断与开放净变化、Overall差值pp及按832张图配对bootstrap 5000次seed42未校正95%区间依次为 209/190、+14/+5、+0.3036 [−0.3691,0.9795]；204/243、−13/−26、−0.6231 [−1.3304,0.0640]；198/247、−7/−42、−0.7829 [−1.4797,−0.0655]。seed44参与初筛，P30优势未在45/46复现。
对已存的 qdpt7_baselines_no_instruction_seed44_20261215/lora_r2 第5轮（3825/6259），P30 seed44 改对282/改错260，YN +58、Free −36，+0.3515pp [−0.4471,1.1817]。P20 seed44 改对283/改错280，YN +44、Free −41，+0.0479pp [−0.7386,0.8741]。仅匹配第五轮的验证对照，LoRA 选轮待完成。

## 2026-12-31 09:39:52 +08 PathVQA · p30_confirm 第五组 select_lora_r2 · seed44

队列 13a5fb6 完成，exit 0，shutdown=0。复用原始监督 LoRA-r2 五轮训练 pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1（data42），仅补第 3、4 轮推理。Validation 无指令 raw greedy32，逐项核实权重、6259 题均成功、与 W3 图像和题目及答案类型匹配。按 04 选第 5 轮，较第 4 轮多对 23 题。按图聚类 95% CI，耗时单位秒。

| epoch | 正确 | Overall | YN | Free | how | other | what | when | where | why | 开放宏 | CI低 | CI高 | TTFT均值 | 加权TPOT | 请求均值 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 3741 | 59.7699 | 90.496 | 29.1321 | 12.4031 | 7.1429 | 23.0377 | 0 | 75.3056 | 4.7619 | 20.4419 | 58.2135 | 61.2609 | 0.06592 | 0.025174 | 0.128092 |
| 4 | 3802 | 60.7445 | 91.52 | 30.0574 | 12.4031 | 7.1429 | 24.0973 | 7.6923 | 75.5501 | 4.7619 | 21.9413 | 59.2318 | 62.1908 | 0.067193 | 0.025837 | 0.133103 |
| 5 | 3825 | 61.112 | 91.616 | 30.6956 | 13.1783 | 7.1429 | 24.4898 | 7.6923 | 77.7506 | 4.7619 | 22.5026 | 59.5516 | 62.571 | 0.069871 | 0.029693 | 0.142597 |

输出根 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/，第 3、4 轮位于 阶段一/WG/w3_controls_20261231_003550_668004/select_lora_r2/seed44/epoch_{3,4}/pathvqa_{summary,comparisons,predictions}.json，选轮汇总为 select_lora_r2/selection.json。第 5 轮复用 qdpt7_baselines_no_instruction_seed44_20261215/lora_r2/ 同名文件。与上节 seed44 末轮配对结果一致。

## 2026-12-31 PathVQA · CoCoOp-style 参数匹配及原宽度 · seed44

队列 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/cocoop_pair_20261231_094412_686194，8b502b5，stage=completed，shutdown=0。冻结基座，19,654 条训练样本，seed44/data42，P20，原始监督，AdamW Prompt/Meta-Net 0.3/3e-4，线性调度预热3%，batch2修正累积16，均从头训练5轮，仅改变 Meta-Net 瓶颈宽度。每组无指令 Validation raw greedy32，6259 题均成功。按 04 验证集 Overall 在第3/4/5轮中选最高，均选第5轮。每个实验的目录为队列目录下同名子目录，包含 train_report.json、selection.json、eval_validation_no_instruction/epoch_{3,4,5}/pathvqa_{summary,comparisons,predictions}.json。

- pathvqa_cocoop_style_p20_h354_native_5ep_seed44，1866594 参数，训练 9411.0905s，loss 0.6929772242104135，峰值 23616514560 bytes，完成于 2026-12-31T12:58:57+08:00。
- pathvqa_cocoop_style_p20_h160_native_5ep_seed44，873120 参数，训练 9456.5987s，loss 0.7108940329202792，峰值 23598756864 bytes，完成于 2026-12-31T16:13:53+08:00。

| 宽度 | 轮 | 正确 | Overall | YN | Free | how | other | what | when | where | why | 开放宏 | 聚类95%CI低 | 高 | TTFT均值s | 加权TPOT s | 请求均值s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h354 | 3 | 3585 | 57.2775 | 89.056 | 25.5903 | 10.0775 | 7.1429 | 20.0549 | 0 | 67.4817 | 4.7619 | 18.2532 | 55.7182 | 58.7311 | 0.05936 | 0.016443 | 0.105804 |
| h354 | 4 | 3702 | 59.1468 | 90.528 | 27.8558 | 11.6279 | 7.1429 | 22.449 | 7.6923 | 69.1932 | 4.7619 | 20.4779 | 57.6952 | 60.5853 | 0.060969 | 0.016647 | 0.109689 |
| h354 | 5 | 3781 | 60.409 | 91.008 | 29.8979 | 10.0775 | 7.1429 | 23.7441 | 7.6923 | 77.2616 | 4.7619 | 21.78 | 58.8993 | 61.8253 | 0.063322 | 0.017485 | 0.116368 |
| h160 | 3 | 3636 | 58.0923 | 89.984 | 26.2923 | 8.5271 | 14.2857 | 20.8006 | 0 | 68.4597 | 4.7619 | 19.4725 | 56.646 | 59.4551 | 0.057691 | 0.018071 | 0.106294 |
| h160 | 4 | 3682 | 58.8273 | 90.72 | 27.0262 | 9.3023 | 14.2857 | 21.3501 | 0 | 70.4156 | 4.7619 | 20.0193 | 57.3139 | 60.1985 | 0.058707 | 0.016378 | 0.105386 |
| h160 | 5 | 3765 | 60.1534 | 91.136 | 29.2597 | 10.8527 | 14.2857 | 23.4301 | 0 | 74.0831 | 4.7619 | 21.2356 | 58.67 | 61.479 | 0.0622 | 0.018091 | 0.113849 |

对照 WG/20261221_115122_7160/w3/eval_validation_no_instruction/epoch_5，W3 P20 用90/10监督，seed44 3828/6259。逐题核对ID、图像、问题、参考答案和类型，按832图配对bootstrap 5000次seed42，差为前者减后者，未校正区间仅反映固定权重的验证样本波动。监督方式有差异，无法单独归因于结构。

| 对照 | 分组 | 改对 | 改错 | 净增 | 差值pp | 95%低 | 高 |
|---|---|---|---|---|---|---|---|
| w3-h354 | all | 273 | 226 | 47 | 0.75092 | 0.01611 | 1.46205 |
| w3-h354 | yn | 133 | 70 | 63 | 2.016 | 1.13663 | 2.89719 |
| w3-h354 | free | 140 | 156 | -16 | -0.51053 | -1.67798 | 0.59413 |
| w3-h160 | all | 283 | 220 | 63 | 1.00655 | 0.25019 | 1.70492 |
| w3-h160 | yn | 124 | 65 | 59 | 1.888 | 1.00878 | 2.77515 |
| w3-h160 | free | 159 | 155 | 4 | 0.12763 | -1.09998 | 1.27333 |
| h354-h160 | all | 213 | 197 | 16 | 0.25563 | -0.42095 | 0.93309 |
| h354-h160 | yn | 94 | 98 | -4 | -0.128 | -0.99016 | 0.74964 |
| h354-h160 | free | 119 | 99 | 20 | 0.63816 | -0.43778 | 1.69113 |

## 2027-01-01 PathVQA · 第 15c 项主对照补种子 · 5d8ce6f

队列 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/baseline_seeds_20261231_173332_699451，stage=completed，2027-01-01 13:17:24 +08 结束，shutdown=0。下列同名实验目录含 train_report.json、selection.json、eval_validation_no_instruction/epoch_{3,4,5}/pathvqa_{summary,comparisons,predictions}.json。
相对各自 seed44 仅改模型种子，data42，原始监督，修正梯度累积，五轮。CoCoOp P20 h354，Prompt/Meta-Net 0.3/3e-4，batch2×16。全模型注意力 LoRA-r2，alpha4，dropout0.05，1e-4，batch1×32。无指令 Validation raw greedy32，核对 27 份验证结果，每份 6259 题均成功，权重、问题、图像、参考和类型逐一对齐。按第04项取第3/4/5轮中验证 Overall 最高者，同分取较早轮次。

- pathvqa_cocoop_style_p20_h354_native_5ep_seed45，1866594 参数，训练 9425.3219s，loss 0.6825883747504009，峰值 23616514560 bytes，选第 5 轮，2026-12-31T20:48:41+08:00 完成。
- pathvqa_cocoop_style_p20_h354_native_5ep_seed46，1866594 参数，训练 9494.5259s，loss 0.7053749515564461，峰值 23616514560 bytes，选第 5 轮，2027-01-01T00:03:58+08:00 完成。
- pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed45，1769472 参数，训练 21020.6897s，loss 0.5938566963071745，峰值 20713274880 bytes，选第 5 轮，2027-01-01T06:38:28+08:00 完成。
- pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed46，1769472 参数，训练 21370.5991s，loss 0.5945056529161407，峰值 20713274880 bytes，选第 4 轮，2027-01-01T13:17:24+08:00 完成。

| 方法 | seed | 轮 | 正确 | Overall | YN | Free | how | other | what | when | where | why | 开放宏 | 聚类95%CI低 | 高 | TTFT均值s | 加权TPOT s | 请求均值s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h354 | 45 | 3 | 3652 | 58.348 | 90.688 | 26.1008 | 6.9767 | 7.1429 | 20.3297 | 0 | 70.9046 | 0 | 17.559 | 56.9299 | 59.7919 | 0.058724 | 0.016386 | 0.106087 |
| h354 | 45 | 4 | 3729 | 59.5782 | 91.36 | 27.8877 | 10.8527 | 7.1429 | 22.3705 | 0 | 70.4156 | 4.7619 | 19.2573 | 58.1829 | 60.9463 | 0.060141 | 0.0168 | 0.112133 |
| h354 | 45 | 5 | 3775 | 60.3131 | 91.52 | 29.1959 | 10.8527 | 7.1429 | 23.1947 | 7.6923 | 75.0611 | 4.7619 | 21.4509 | 58.8216 | 61.7071 | 0.061535 | 0.017175 | 0.113361 |
| h354 | 46 | 3 | 3625 | 57.9166 | 89.568 | 26.3561 | 7.7519 | 7.1429 | 20.7614 | 0 | 69.6822 | 4.7619 | 18.35 | 56.4226 | 59.3486 | 0.055361 | 0.016324 | 0.101182 |
| h354 | 46 | 4 | 3662 | 58.5077 | 90.112 | 26.9943 | 10.0775 | 7.1429 | 21.3108 | 0 | 70.4156 | 4.7619 | 18.9514 | 57.0295 | 59.8493 | 0.060849 | 0.017198 | 0.111387 |
| h354 | 46 | 5 | 3755 | 59.9936 | 90.816 | 29.2597 | 11.6279 | 7.1429 | 23.1947 | 7.6923 | 75.3056 | 4.7619 | 21.6209 | 58.4854 | 61.3854 | 0.060869 | 0.016329 | 0.109246 |
| r2 | 45 | 3 | 3753 | 59.9617 | 91.456 | 28.5578 | 11.6279 | 7.1429 | 22.6845 | 0 | 73.3496 | 4.7619 | 19.9278 | 58.4545 | 61.3989 | 0.063862 | 0.027384 | 0.129369 |
| r2 | 45 | 4 | 3805 | 60.7925 | 91.84 | 29.8341 | 12.4031 | 7.1429 | 23.9403 | 7.6923 | 74.8166 | 4.7619 | 21.7929 | 59.2283 | 62.2411 | 0.067631 | 0.024689 | 0.130401 |
| r2 | 45 | 5 | 3813 | 60.9203 | 91.648 | 30.2808 | 13.1783 | 7.1429 | 24.3721 | 7.6923 | 75.3056 | 4.7619 | 22.0755 | 59.4137 | 62.3579 | 0.067267 | 0.024563 | 0.1313 |
| r2 | 46 | 3 | 3739 | 59.738 | 90.976 | 28.5897 | 11.6279 | 7.1429 | 22.5275 | 0 | 74.8166 | 0 | 19.3525 | 58.1657 | 61.2194 | 0.06019 | 0.024593 | 0.118482 |
| r2 | 46 | 4 | 3818 | 61.0002 | 91.52 | 30.568 | 13.1783 | 7.1429 | 24.529 | 7.6923 | 76.5281 | 4.7619 | 22.3054 | 59.4311 | 62.5107 | 0.063605 | 0.024604 | 0.125771 |
| r2 | 46 | 5 | 3796 | 60.6487 | 91.136 | 30.2489 | 13.1783 | 7.1429 | 23.8619 | 7.6923 | 78.2396 | 4.7619 | 22.4795 | 59.0672 | 62.171 | 0.064493 | 0.026021 | 0.132496 |

复用 WG/w3_controls_20261231_003550_668004/select_p20 和 select_lora_r2 的选轮清单，及 WG/cocoop_pair_20261231_094412_686194 下 h354 seed44。W3 P20 用90/10，两个基线用原始监督。三种子均值±样本标准差，分项为三种子均值。

| 方法 | seed44 | seed45 | seed46 | Overall | YN | Free |
|---|---|---|---|---|---|---|
| W3 | 61.1599 | 60.8404 | 60.6646 | 60.8883±0.2511 | 92.5013 | 29.3661 |
| h354 | 60.409 | 60.3131 | 59.9936 | 60.2386±0.2175 | 91.1147 | 29.4512 |
| r2 | 61.112 | 60.9203 | 61.0002 | 61.0108±0.0963 | 91.5947 | 30.5148 |

W3 减基线，按 832 图配对重采样 5000 次 seed42，未校正百分位区间。汇总行先逐题均分三个种子再按图重采样，净题数为均值。区间反映固定训练结果下的样本波动，未覆盖选轮和训练种子的不确定性。此为验证集比较，监督不同，不能据此分离架构收益。

| 基线 | seed | 改对 | 改错 | 净增 | YN净增 | Free净增 | 差值pp | 95%低 | 高 |
|---|---|---|---|---|---|---|---|---|---|
| h354 | 44 | 273 | 226 | 47 | 63 | -16 | 0.75092 | 0.01611 | 1.46205 |
| h354 | 45 | 273 | 240 | 33 | 17 | 16 | 0.52724 | -0.22355 | 1.26189 |
| h354 | 46 | 264 | 222 | 42 | 50 | -8 | 0.67103 | 0.01529 | 1.32667 |
| h354 | mean | — | — | 40.6667 | 43.3333 | -2.6667 | 0.64973 | 0.16777 | 1.1257 |
| r2 | 44 | 283 | 280 | 3 | 44 | -41 | 0.04793 | -0.73858 | 0.87407 |
| r2 | 45 | 276 | 281 | -5 | 13 | -18 | -0.07988 | -0.87678 | 0.76288 |
| r2 | 46 | 242 | 263 | -21 | 28 | -49 | -0.33552 | -1.09012 | 0.41494 |
| r2 | mean | — | — | -7.6667 | 28.3333 | -36 | -0.12249 | -0.69873 | 0.46972 |

## 2027-01-01 17:42:17 +08 · 第17项 SLAKE-English W3 P20 seed44 学习率初筛

队列 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/slake_en_w3_lr_20270101_132312_733119，b9ea26c，stage=completed，shutdown=0。每项训练日志及 train_report.json 位于下表同名实验目录，第 3/4/5 轮 checkpoints 均已核实；结果在各自 eval_validation/epoch_5/slake_{summary,comparisons,predictions,details}.json，队列根 selection.json 记录选择。
固定训练 seed44、data42，英文训练4918题，W3 P20、Visual18、5/11/17、3×64，1,864,963 参数，90/10，batch2 修正累积16，AdamW 线性调度预热3%。四组独立初始化，仅同步改变 value_projection 和 prefix_output 学习率。仅第五轮英文 Validation 1053题，默认英文短答模板、raw greedy32、SLAKE VQA 标准化匹配，逐题核对题号、题文、类型、语言、参考答案，均无缺失及多余预测。以下准确率单位%，时间单位秒。

| 实验 | 正确 | Overall | CLOSED | OPEN | VQA | KVQA | 训练耗时 | loss | 峰值 bytes | TTFT均值 | 加权 TPOT | 平均请求耗时 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w3_slake_en_p20_seed44_answer90_stop10_lr1e-4_5ep | 834 | 79.2 | 87.44 | 73.69 | 81.51 | 65.81 | 3732.4587 | 0.39131278527247443 | 23975745536 | 0.076449 | 0.016598 | 0.118953 |
| w3_slake_en_p20_seed44_answer90_stop10_lr2e-4_5ep | 842 | 79.96 | 87.2 | 75.12 | 82.41 | 65.81 | 3737.434 | 0.36553392472205226 | 23975745536 | 0.076973 | 0.016631 | 0.119663 |
| w3_slake_en_p20_seed44_answer90_stop10_lr3e-4_5ep | 836 | 79.39 | 86.26 | 74.8 | 81.4 | 67.74 | 3739.1587 | 0.3599364412295354 | 23975745536 | 0.07527 | 0.016542 | 0.119251 |
| w3_slake_en_p20_seed44_answer90_stop10_lr5e-4_5ep | 843 | 80.06 | 87.68 | 74.96 | 82.74 | 64.52 | 3739.2846 | 0.3625752945999046 | 23975745536 | 0.077042 | 0.016749 | 0.12055 |

按第04项末轮正确数选 5e-4。5e-4 减各档的配对差值，按 qid 关联 96 张图，图像簇有放回重采样5000次，seed42，题加权95%百分位区间，未做多重比较或选参偏差校正。

| 对照 | 改对 | 改错 | CLOSED净增 | OPEN净增 | 差值pp | 95%低 | 95%高 |
|---|---|---|---|---|---|---|---|
| 1e-4 | 36 | 27 | 1 | 8 | 0.8547 | -0.4831 | 2.17813 |
| 2e-4 | 40 | 39 | 2 | -1 | 0.09497 | -1.57263 | 1.79415 |
| 3e-4 | 41 | 34 | 6 | 1 | 0.66477 | -0.99471 | 2.26849 |

单种子验证，三组区间均跨零。第3/4轮留待正式选轮，Test 未运行。历史 A1、C-qmap 采用无指令验证，不能直接据此比较架构。

## 2027-01-01 18:23:10 +08 · 第17项补充 SLAKE-English W3 P20 seed44 无指令验证

输出根目录 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/slake_en_w3_no_instruction_20270101_182310_742442，b9ea26c，shutdown=0。复用相邻 slake_en_w3_lr_20270101_132312_733119 下各同名实验 checkpoints/epoch_5，仅移除英文短答指令，seed44/data42，90/10，Validation 96图1053题（CLOSED 422、OPEN 631），greedy32、raw、VQA normalized EM。结果在各实验 eval_validation_no_instruction/epoch_5/slake_{summary,comparisons,predictions,details}.json。按题号、题文、参考答案和类型核对，差值为无指令减有指令，图像簇配对 bootstrap 5000 次 seed42，题加权百分位95%区间。

w3_slake_en_p20_seed44_answer90_stop10_lr1e-4_5ep，18:25:35 完成，839/1053=79.68%，CLOSED/OPEN 85.55/75.75，VQA/KVQA 81.96/66.45，TTFT均值/加权TPOT/请求均值 0.076271/0.018319/0.126135 秒。相对834题，标准化答案变化123题，改对30、改错25，CLOSED −8、OPEN +13，净 +0.47483pp [−1.02043,1.97931]。

同一队列 18:32:37 +08 完成，stage=completed，shutdown=0。以下三组沿用本节输出路径、seed44/data42 和评估设置，准确率单位 %，时间单位秒，原正确数为同权重英文短答结果，变化题数按标准化答案计算。

| 实验 | 完成 | 正确 | Overall | CLOSED | OPEN | VQA | KVQA | TTFT均值 | 加权TPOT | 平均请求耗时 | 原正确数 | 变化 | 改对 | 改错 | CLOSED净增 | OPEN净增 | 差值pp | 95%低 | 95%高 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w3_slake_en_p20_seed44_answer90_stop10_lr2e-4_5ep | 18:27:56 | 859 | 81.58 | 87.68 | 77.5 | 83.18 | 72.26 | 0.075977 | 0.016599 | 0.122575 | 842 | 106 | 32 | 15 | 2 | 15 | 1.61443 | 0.28929 | 2.98658 |
| w3_slake_en_p20_seed44_answer90_stop10_lr3e-4_5ep | 18:30:16 | 862 | 81.86 | 86.97 | 78.45 | 83.74 | 70.97 | 0.076181 | 0.016547 | 0.121753 | 836 | 122 | 46 | 20 | 3 | 23 | 2.46914 | 1.05965 | 3.86972 |
| w3_slake_en_p20_seed44_answer90_stop10_lr5e-4_5ep | 18:32:37 | 863 | 81.96 | 88.63 | 77.5 | 83.3 | 74.19 | 0.075799 | 0.016653 | 0.121891 | 843 | 116 | 38 | 18 | 4 | 16 | 1.89934 | 0.63809 | 3.22275 |

无指令第5轮 5e-4 减各档，同样按图配对，单种子探索性区间，未校正选参和多重比较。

| 对照 | 变化 | 改对 | 改错 | CLOSED净增 | OPEN净增 | 差值pp | 95%低 | 95%高 |
|---|---|---|---|---|---|---|---|---|
| 1e-4 | 135 | 50 | 26 | 13 | 11 | 2.2792 | 0.7992 | 3.66339 |
| 2e-4 | 124 | 34 | 30 | 4 | 0 | 0.37987 | -1.05364 | 1.80207 |
| 3e-4 | 117 | 34 | 33 | 7 | -6 | 0.09497 | -1.38635 | 1.5625 |

## 2027-01-01 22:36:07 +08 第18项 SLAKE-English 主表 seed44 无指令选轮

73d4d3b，19:36:31 开始，stage=completed，shutdown=0。根目录 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/。队列 slake_en_main44_20270101_193631_745791，子目录为以下完整实验名，含 selection.json；各轮结果在子目录 eval_validation_no_instruction/epoch_{3,4,5}/slake_{summary,comparisons,predictions,details}.json。W3 训练及权重位于同根 slake_en_w3_lr_20270101_132312_733119 下同名实验，第5轮结果复用 slake_en_w3_no_instruction_20270101_182310_742442 下同名实验。两条基线本次训练。英文训练4918题，seed44/data42、5轮、有效batch32，Validation 1053题，原问题、greedy32、raw、VQA标准化匹配，逐轮核对题号、题文、答案、权重以及成功请求数。按正确数选第3/4/5轮，同分取早。

- w3_slake_en_p20_seed44_answer90_stop10_lr5e-4_5ep，W3 P20 90/10，2×16，读写5e-4，1,864,963参数，训练3739.2846s，loss 0.3625752945999046，峰值23975745536 bytes，19:41:13 选5。
- slake_en_lora_full_model_attention_r2_native_5ep_seed44，LoRA-r2 全模型注意力，原始监督，1×32，1e-4，1,769,472参数，训练6041.941s，loss 0.2327142334603644，峰值21033175040 bytes，21:30:07 选5。
- slake_en_cocoop_style_p20_h354_native_5ep_seed44，CoCoOp P20 h354，原始监督，2×16，0.3/3e-4，1,866,594参数，训练3529.7049s，loss 0.19286624022892543，峰值24026108928 bytes，22:36:07 选4。

| 方法 | 轮 | 正确 | Overall% | CLOSED | OPEN | VQA | KVQA | TTFT均值s | 加权TPOT s | 请求均值s |
|---|---|---|---|---|---|---|---|---|---|---|
| W3 | 3 | 843 | 80.06 | 87.2 | 75.28 | 81.96 | 69.03 | 0.077634 | 0.016488 | 0.122272 |
| W3 | 4 | 857 | 81.39 | 87.91 | 77.02 | 82.52 | 74.84 | 0.075521 | 0.016831 | 0.122336 |
| W3 | 5 | 863 | 81.96 | 88.63 | 77.5 | 83.3 | 74.19 | 0.075799 | 0.016653 | 0.121891 |
| r2 | 3 | 844 | 80.15 | 84.6 | 77.18 | 81.51 | 72.26 | 0.076313 | 0.024532 | 0.135788 |
| r2 | 4 | 860 | 81.67 | 85.07 | 79.4 | 82.74 | 75.48 | 0.076622 | 0.024695 | 0.138431 |
| r2 | 5 | 869 | 82.53 | 85.31 | 80.67 | 83.18 | 78.71 | 0.078704 | 0.025015 | 0.141317 |
| h354 | 3 | 828 | 78.63 | 83.65 | 75.28 | 80.4 | 68.39 | 0.075883 | 0.016307 | 0.122056 |
| h354 | 4 | 858 | 81.48 | 84.12 | 79.71 | 82.74 | 74.19 | 0.07511 | 0.016613 | 0.120576 |
| h354 | 5 | 855 | 81.20 | 83.89 | 79.4 | 82.41 | 74.19 | 0.075598 | 0.016008 | 0.121941 |

## 2027-01-02 18:39:47 +08 第19项 SLAKE-English seed45、46 及三种子选轮汇总

新结果 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/revision_day19_20270102_103239_770638/ 下表实验名目录的 train_report.json、selection.json、eval_validation_no_instruction/epoch_{3,4,5}/slake_{summary,comparisons,predictions,details}.json。队列启动提交25e7388，期间部署 Single17-FixedGate 至776490b。seed44 复用上节第18项。只改变模型种子，沿用英文4918题、data42、五轮、有效batch32，W3 90/10 5e-4，LoRA-r2 原始监督 1e-4，CoCoOp h354 原始监督 0.3/3e-4。原问题 greedy32 raw，Validation 1053题，核对27份摘要、逐题身份、参考答案、正确数及权重，均为1053次成功请求。第3/4/5轮按正确数选轮，同分取早。

| 实验 | 选轮 | 训练秒 | loss | 峰值bytes | 结束时间 |
|---|---|---|---|---|---|
| slake_en_cocoop_style_p20_h354_native_5ep_seed45 | 5 | 3542.8203 | 0.19339968833056362 | 24026108928 | 2027-01-02T14:35:57+08:00 |
| slake_en_cocoop_style_p20_h354_native_5ep_seed46 | 5 | 3537.8555 | 0.18934889977628536 | 24026108928 | 2027-01-02T18:39:47+08:00 |
| slake_en_lora_full_model_attention_r2_native_5ep_seed45 | 5 | 5946.0879 | 0.23329903003457306 | 21033175040 | 2027-01-02T13:29:48+08:00 |
| slake_en_lora_full_model_attention_r2_native_5ep_seed46 | 5 | 5990.5249 | 0.23428558188599424 | 21033175040 | 2027-01-02T17:33:37+08:00 |
| w3_slake_en_p20_seed45_answer90_stop10_lr5e-4_5ep | 4 | 3736.0241 | 0.35650831182281695 | 23975745536 | 2027-01-02T11:42:19+08:00 |
| w3_slake_en_p20_seed46_answer90_stop10_lr5e-4_5ep | 5 | 3731.2329 | 0.36247693996924857 | 23975745536 | 2027-01-02T15:45:22+08:00 |

| 方法 | seed | 轮 | 正确 | Overall% | CLOSED | OPEN | VQA | KVQA | TTFT均值s | 加权TPOT s | 请求均值s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| h354 | 45 | 3 | 833 | 79.11 | 85.78 | 74.64 | 79.96 | 74.19 | 0.074274 | 0.01663 | 0.118737 |
| h354 | 45 | 4 | 867 | 82.34 | 86.49 | 79.56 | 82.96 | 78.71 | 0.074333 | 0.016553 | 0.119946 |
| h354 | 45 | 5 | 879 | 83.48 | 88.39 | 80.19 | 83.85 | 81.29 | 0.075202 | 0.016787 | 0.120843 |
| h354 | 46 | 3 | 838 | 79.58 | 84.36 | 76.39 | 81.63 | 67.74 | 0.076173 | 0.016674 | 0.122641 |
| h354 | 46 | 4 | 859 | 81.58 | 85.07 | 79.24 | 82.07 | 78.71 | 0.076404 | 0.016382 | 0.122394 |
| h354 | 46 | 5 | 860 | 81.67 | 85.31 | 79.24 | 82.29 | 78.06 | 0.076057 | 0.016485 | 0.121669 |
| r2 | 45 | 3 | 844 | 80.15 | 85.07 | 76.86 | 81.4 | 72.9 | 0.07712 | 0.024574 | 0.136674 |
| r2 | 45 | 4 | 857 | 81.39 | 85.07 | 78.92 | 82.29 | 76.13 | 0.077236 | 0.02583 | 0.142041 |
| r2 | 45 | 5 | 862 | 81.86 | 85.07 | 79.71 | 82.63 | 77.42 | 0.078288 | 0.02727 | 0.144978 |
| r2 | 46 | 3 | 844 | 80.15 | 84.12 | 77.5 | 81.51 | 72.26 | 0.080326 | 0.027802 | 0.145651 |
| r2 | 46 | 4 | 857 | 81.39 | 84.83 | 79.08 | 82.18 | 76.77 | 0.077478 | 0.024575 | 0.139804 |
| r2 | 46 | 5 | 861 | 81.77 | 85.07 | 79.56 | 82.52 | 77.42 | 0.078267 | 0.025014 | 0.141376 |
| W3 | 45 | 3 | 825 | 78.35 | 84.83 | 74.01 | 80.51 | 65.81 | 0.077983 | 0.017023 | 0.125182 |
| W3 | 45 | 4 | 868 | 82.43 | 88.86 | 78.13 | 83.85 | 74.19 | 0.076851 | 0.016595 | 0.122684 |
| W3 | 45 | 5 | 855 | 81.2 | 86.97 | 77.34 | 82.96 | 70.97 | 0.078236 | 0.017863 | 0.126206 |
| W3 | 46 | 3 | 827 | 78.54 | 86.49 | 73.22 | 80.62 | 66.45 | 0.076728 | 0.016868 | 0.122144 |
| W3 | 46 | 4 | 855 | 81.2 | 86.97 | 77.34 | 82.96 | 70.97 | 0.077054 | 0.016761 | 0.121411 |
| W3 | 46 | 5 | 859 | 81.58 | 86.97 | 77.97 | 83.18 | 72.26 | 0.07645 | 0.017169 | 0.123811 |

选轮后三种子验证均值±样本SD，分项均值为CLOSED/OPEN。固定种子逐题平均，按96张图有放回配对bootstrap 5000次seed42，差值单位pp，题加权百分位95%区间，未校正多重比较、选参及重训不确定性。
- W3 81.98797±0.42823%，88.15166/77.86582%。
- r2 82.05128±0.41395%，85.15008/79.97887%。
- h354 82.20956±1.10069%，85.93997/79.71474%。
- W3 减 r2，Overall -0.06331 [-1.20985, 1.10276]，CLOSED 3.00158 [1.49368, 4.63179]，OPEN -2.11305 [-3.84428, -0.44414]。
- W3 减 h354，Overall -0.22159 [-1.27507, 0.84359]，CLOSED 2.21169 [0.78793, 3.67707]，OPEN -1.84892 [-3.2628, -0.46438]。

2027-01-02 18:51:28 +08 w3_pathvqa_single17_seed44_answer90_stop10_lr3e4_5ep，第24项 PathVQA seed44/data42 单头17，90/10、3e-4，补第3轮无指令 Validation raw greedy32，3702/6259=59.1468%，YN/Free 91.488/26.8985，how/other/what/when/where/why 7.7519/7.1429/21.2323/0/70.9046/4.7619，开放宏18.6323。832图 bootstrap 2000次seed42 95% CI [57.6333,60.5723]。平均TTFT/加权TPOT/平均请求秒 0.057262/0.016648/0.102745。/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/revision_day19_20270102_103239_770638/w3_pathvqa_single17_seed44_answer90_stop10_lr3e4_5ep/eval_validation_no_instruction/epoch_3/pathvqa_summary.json。

## 2027-01-02 第24项 PathVQA Single17 seed44、45 无指令选轮

根 /root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/WG/，队列 revision_day19_20270102_103239_770638，子目录为以下实验名，含 selection.json 及 eval_validation_no_instruction/epoch_{3,4,5}/pathvqa_{summary,comparisons,predictions}.json。W3 单头17，保留动态门控和三路投影，1,565,699参数，data42，90/10、读写3e-4、2×16、五轮。Validation 原问题 raw greedy32，6259题每轮均成功，正确数选轮，同分取早。分项为准确率%，按832图聚类95% CI，耗时秒。

- w3_pathvqa_single17_seed44_answer90_stop10_lr3e4_5ep，19:04:25 +08 选5。第3轮见上条，第4轮本次补验，训练及第5轮复用同根 w3_controls_20261225_093520_427819/pathvqa_single17_seed44。训练9971.6414s，loss 0.9500955987945805，峰值22997943296 bytes。
- w3_pathvqa_single17_seed45_answer90_stop10_lr3e4_5ep，22:29:35 +08 选5。训练10058.0152s，loss 0.9813860451302877，峰值22997943296 bytes。

| seed | 轮 | 正确 | Overall | YN | Free | how | other | what | when | where | why | 开放宏 | 95%低 | 高 | TTFT均值 | 加权TPOT | 请求均值 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|44|4|3724|59.4983|91.936|27.1538|6.9767|7.1429|22.135|0|67.4817|4.7619|18.083|58.0373|60.9096|0.063935|0.016647|0.113929|
|44|5|3811|60.8883|92.512|29.3555|9.3023|7.1429|23.7441|0|73.5941|4.7619|19.7575|59.3998|62.2875|0.06336|0.016183|0.111695|
|45|3|3673|58.6835|90.432|27.0262|8.5271|7.1429|21.1538|0|72.3716|0|18.1992|57.2269|60.1039|0.060214|0.018209|0.110328|
|45|4|3715|59.3545|91.136|27.6643|9.3023|7.1429|22.6452|0|67.7262|0|17.8028|57.9087|60.7984|0.061394|0.016671|0.109825|
|45|5|3811|60.8883|92.032|29.8341|10.8527|7.1429|24.2936|0|73.3496|4.7619|20.0668|59.3991|62.276|0.060427|0.016765|0.108541|
