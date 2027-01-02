## 2026-10-09 五轮/七轮V10修正版CPU轨迹对比

精确绑定102158_643548五轮与151030_637257七轮；配置/初始化审计一致，预算调度3075/warmup93→4305/warmup130。update20 loss已分岔，update21前缀尺度先明显分开；七轮第5轮不是原五轮终点，仍约29.49%基础LR。七轮e5/6/7 loss均值.58358/.53909/.50103，而FF23.3567/22.2719/21.8251持续下降；融合熵.64037/.61668/.62958并非单调集中，偏移/P20约.36、LN后RMS约1，未见比例爆炸。不能只解释为额外两轮过拟合；调度与早期路径分岔是线索，不能定因果。初始前向统计相同但梯度不逐位同，数据逐batch顺序及固定样本向量缺失。完整报告/10图/JSON在pathvqa/outputs/v10_5ep_7ep_cpu_comparison_20261009/，仅CPU读日志，无GPU/重推理/新训练。停止；账本与相关代码留待后续提交。

## 2026-10-09 V10条件头修正版7轮：负结果

PathVQA44/42，预算5→7并重排warmup/linear，从零训练；epoch5/6/7 Overall56.4307/55.7437/55.8396，Free-form23.3567/22.2719/21.8251。预定epoch7对原修正版5轮Overall -2.8439pp，95%图像簇配对CI[-3.7909,-1.9147]；Free-form -5.3925，CI[-6.9910,-3.8168]；对V1 Overall -3.4990，CI[-4.4141,-2.5827]。同epoch5已低2.2528pp，不能只解释为最后两轮过拟合；机制需轨迹证据，不追加训练。1691043参数、15073.5807秒、峰值25000120320bytes；commit b2724f30e18f8b559fa97dd6550677953a87226c，服务器产物pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_7ep_seed44_20261009_151030_637257。保留原五轮修正版和V1，最后一试待用户选择。完整精确JSON另存本机cpu_curve_audit_20261009/v10_7ep_user_result.json。

## 2026-10-09 V10条件头修正版epoch3/4补评估完成

七轮新实验已准备、尚未运行：`pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_7ep_seed44`；仅预算延长，保存/评估5/6/7，固定7主结果，对原修正版5轮58.6835与V1五轮59.3386配对。动态步数绘图；从零训练，不将七轮中的epoch5当作原五轮同轨迹。用户启动GPU，失败即停，无重试/关机/Test/其他seed。

同一PathVQA seed44五轮运行的完整Validation：epoch3/4/5 Overall57.1337/58.0284/58.6835，Yes/No89.0880/89.9200/90.2400，Free-form25.2712/26.2285/27.2176，what19.5055/21.0361/22.0958；where68.7042/66.5037/66.9927。epoch4图像簇95%CI[56.60,59.46]，832图；轮间配对未提供。支持到第五轮仍有总体和开放回答验证收益，不能外推更多轮必涨或认定LR过低。固定epoch5主结果不改。产物 `pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548/epoch3_4_validation_20261009_143119/`（服务器）。无新训练/Test/seed。

# Experiment Result Summary

- 2026-10-09 V10条件头修正版只读曲线：四组图已在 `pathvqa/outputs/cpu_curve_audit_20261009/` 生成。末轮loss窗口均值前半.5752→后半.5480；warmup后仅1/149梯度记录点被clip1限制；LN后RMS≈1、末段偏移/P20≈.32；有效融合地图熵约1→.641，已非均匀。没有长期裁剪或后期尺度爆炸迹象，不证明定位有效，也不能由训练loss下降推断多训泛化收益。缺摘要向量/固定样本轨迹等，不补跑。助手仅CPU/日志读取，无GPU操作。

## 2026-10-09 V10条件头修正版已完成（覆盖同名仅准备状态）

- `pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44`，PathVQA44/42，从零5轮、fixed epoch5完整Validation：Overall58.6835，Yes/No90.2400，Free-form27.2176，what22.0958/where66.9927；1691043参数，训练10773.9051秒，峰值25000120320bytes。
- 对原V10 +0.9746pp，图像簇配对CI[+0.1117,+1.8222]，独占360/299；对V1 -0.6551pp，CI[-1.5108,+0.1789]，独占286/327。相对V1 where -5.3790pp，探索性CI[-9.5355,-1.2255]；不宣称总体非劣或均匀恢复。
- LN＋默认初始化＋Meta-Net LR3e-4是组合收益，不能独立归因LR；30个共有初值一致、累积归一化修正通过报告。commit4838875e385650d121319599fe776a1f5215733e。
- 输出：`/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_norm_fixed_5ep_seed44_20261009_102158_643548`。精确分项、统计及原文已补主账本；真实训练/诊断轨迹尚未回传，不能据平均loss推断下一档LR；不自动安排余下两试。


- 2026-10-09 V10条件头修正版仅准备：seed44从零五轮/fixed epoch5 Validation，摘要LN＋Meta-Net默认初始化＋LR3e-4组合，总参数预期1,691,043，对原V10 57.7089与V1 59.3386分别配对。原V10不变；不执行其余候选、不增加seed/Test/重试/自动关机。GPU由用户启动，无新成绩或机制结论。

- 2026-10-08 PathVQA V10三seed：代码准备，尚未运行；44→45→46，各自从零五轮/fixed epoch5 Validation，同seed原V1配对10000/seed42，完整成功后汇总mean±sample std(ddof=1)。专用入口先落盘成功/失败及未运行状态，再等待600秒自动关机。GPU全由用户启动；没有新成绩或稳定性结论。

### 2026-10-01：SSH确认原五轮V1三seed真实路径

原版epoch5已通过CPU只读身份/文件完整性核验：seed44=`pathvqa_v1_norm_fixed_5ep_seed44_20260926_2`，45=`pathvqa_v1_norm_fixed_5ep_seed45_20260926`，46=`pathvqa_v1_norm_fixed_5ep_seed46_20260926`，均位于`pathvqa/outputs/visual_selection_prefix/`。报告确认归一化False、五轮、1864963参数，已有Validation59.3386/58.5077/58.7314不变。补齐历史训练commit/版本/成本见主账本；不再将45/46路径标为未知。修复入口固定这三个路径，不取消身份保护。RSVQA V1/LoRA既有Test文件与评分也通过CPU复核，五项GPU任务尚未重启。

### 2026-10-01：SSH确认原五轮V1三seed真实路径

原版epoch5已通过CPU只读身份/文件完整性核验：seed44=`pathvqa_v1_norm_fixed_5ep_seed44_20260926_2`，45=`pathvqa_v1_norm_fixed_5ep_seed45_20260926`，46=`pathvqa_v1_norm_fixed_5ep_seed46_20260926`，均位于`pathvqa/outputs/visual_selection_prefix/`。报告确认归一化False、五轮、1864963参数，已有Validation59.3386/58.5077/58.7314不变。补齐历史训练commit/版本/成本见主账本；不再将45/46路径标为未知。修复入口固定这三个路径，不取消身份保护。RSVQA V1/LoRA既有Test文件与评分也通过CPU复核，五项GPU任务尚未重启。

### 2026-10-01：五项入口预检schema失败，未运行模型

7461be1入口要求旧五轮seed44报告的`visual_prompt_mode`，导致首次预检停止；产物`outputs/five_task_test_suite/precheck_failed_20261001_133024_919726`，无GPU执行或新分数。已兼容历史字段缺失，用明确原V1 method/布局和原日志或训练commit核对学习率；证据缺失仍停，不取消身份保护。等待用户重启，五项实验定义不变。

### 2026-10-01：五项入口预检schema失败，未运行模型

7461be1入口要求旧五轮seed44报告的`visual_prompt_mode`，导致首次预检停止；产物`outputs/five_task_test_suite/precheck_failed_20261001_133024_919726`，无GPU执行或新分数。已兼容历史字段缺失，用明确原V1 method/布局和原日志或训练commit核对学习率；证据缺失仍停，不取消身份保护。等待用户重启，五项实验定义不变。

### 2026-09-30：LoRA-r2 batch2运行失败，batch1重跑待执行

`pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_seed44`（PathVQA seed44/data42）在837/3075步反向OOM，无epoch5成绩。用户确认输出后缀`_1`，精确完整路径未回传。改为microbatch1/累积32、有效batch32，从头运行独立`pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44`，其余五轮配置不变；仅准备，不代启动GPU，不关机。不能把等效batch相同解释成完全相同优化轨迹。

## 2026-09-13 电气评估口径更正

用户确认原评价将相同的18条缺图样本自动计对，并以972为分母。按954条有效样本重新计分，Static Prompt为663/954＝69.50%，CoCoOp-style为671/954＝70.34%，QDPT为681/954＝71.38%；QDPT分别高1.89、1.05个百分点。上述三个整数总数由原两位百分比与已确认的972分母重建，本轮未重新运行模型。LoRA以评估器输出`rank8: score=70.96 evaluated=954`为准，即677/954＝70.96%；旧70.69%及候选687/972属于抄录或统计口径混用。QDPT比LoRA多答对4题，高0.42个百分点。本次单种子结果的排序为Static Prompt < CoCoOp-style < LoRA < QDPT。以下历史记录保留，涉及原电气分数的结论以上述更正为准。

Last updated: 2026-09-06

This file is the concise experiment memory shared by the user and Codex. The complete append-only record remains in `EXPERIMENT_RESULTS.md`.

## Recording Contract

- Add every completed experiment here in summarized form, including failed and negative results.
- Keep exact experiment names, full breakdowns, diagnostics, and output paths in `EXPERIMENT_RESULTS.md`.
- Do not silently remove historical conclusions. Add an explicit correction when later evidence changes an interpretation.
- Experiment scheduling and additions belong in `plan.md`; completed outcomes belong here and in `EXPERIMENT_RESULTS.md`.

## Publication Scope Decision

- 2026-09-06：论文主问题固定为**冻结生成式MLLM中的问题引导动态Prompt适配**，主文用Static LLM Prompt、Static Visual Prompt、Dual Static Prompt、Image-conditioned Prompt和Learned-query Prompt等同范式方法建立对比，不再反复以LoRA为叙事中心。LoRA属于不同适配范式的强参考：正文只简要说明一次并指向附录，附录完整保留PathVQA/SLAKE多seed结果与效率数据；不得删除或模糊SLAKE上的明显差距。取消未运行的LoRA-r4/r16，有限算力优先补同范式Prompt基线和同领域文献表。

## SLAKE Snapshot

| Method | Seeds | Overall | Summary |
|---|---|---:|---|
| Static Prompt Tuning, length 20 | 44 | **74.40** | Best SLAKE result; 51,200 trainable parameters; strongest gains are on KVQA and OPEN questions. |
| 128-slot Attention Pooling MMRL + Relation 0.05 | 44/45/46/47 | **72.94 +/- 0.66** | Scores: 73.93, 72.64, 72.54, 72.64. Strongest MMRL single run is 73.93. |
| Mean Pooling MMRL + Relation 0.05 | 44/45/46/47 | **72.98 +/- 0.49** | Scores: 72.97, 73.26, 73.40, 72.30. Statistically tied with 128-slot pooling and slightly less variable. |
| Alpha-probability Gate | 44/45/46/47 | **72.92 +/- 0.59** | Scores: 73.59, 72.92, 73.02, 72.16. Lower variance than Hard Concrete but no stable mean gain. |
| Hard Concrete Gate | 44/45/46/47 | **72.71 +/- 1.03** | Scores: 72.59, 71.30, 73.50, 73.45. Higher variance than continuous alpha. |
| Alpha-weighted Relation | 45/46/47 | **72.62 +/- 0.46** | Scores: 72.73, 72.11, 73.02. Did not improve uniform Relation weighting. |
| Full Workspace Dynamic Prompt | 44 | **78.37** | 76.90M parameters; 84.09 CLOSED /74.56 OPEN,63.30 KVQA /80.57 VQA,78.79 EN /77.93 ZH. Significant +3.96 over Static Prompt, but Workspace attention is nearly visual-only and parameter efficiency is not yet competitive. |
| Layer17-only Workspace | 44 | **78.37** | 34.90M parameters; exactly ties the three-layer model with70/70 paired exclusive correct (`p=1.0`) while removing54.62% of trainable parameters. This proves retrained removability, not that layers5/11 were inactive; layer17 grows stronger to compensate. |

## PathVQA Snapshot

| Method | Seed | Overall | Yes/No | Free-form | Summary |
|---|---:|---:|---:|---:|---|
| Dynamic Prompt + Sparse Visual, single-pass LR3e-5 | 44 | **57.79** | **89.77** | **25.77** | New best PathVQA point estimate. Standard one-pass `Strip(Block([Rep;h]))` exceeds the shared-S bridge by1.65 Overall and2.56 Free-form with clustered paired CI excluding zero. |
| Asymmetric Shared-S, text-write/visual-readonly [Validation] | 44 | **56.81** | 88.22 | 25.49 | Fixed epoch3 Validation only. Versus the exact57.52 Validation baseline: -0.70 Overall, -1.50 Yes/No, +0.10 Free-form; detached mapping works but makes all three Visual CA anchors text-dominated. |
| Raw Shared-S separate CA residual + P20 | 44 | **54.95** | 88.31 | 21.54 | Correct raw-S keep-P test. Active4% residual significantly loses2.84 Overall and4.23 Free-form; shared CE drives visual CA layers11/17 to96.5%/91.2% visual mass. |
| Raw Shared-S direct2-token Prompt, no P/P0 | 44 | **51.64** | 87.33 | 15.91 | Correct pure-sharing test. Dynamic residual grows to2.83x the low-LR2-token base and loses6.15 Overall; text-anchor capacity/LR is insufficient. |
| Dynamic Prompt + Sparse Visual, historical dual-path LR3e-5 | 44 | **57.51** | 89.62 | 25.35 | Previous numerical reference; paired gains over Dynamic Prompt were significant, but its checkpoint was deleted and its dual execution path is now superseded by the cleaner single-pass result. |
| Dynamic Multimodal Prompt20, Mean Memory, CA256 | 44 | **56.54** | 89.83 | 23.21 | Previous best; versus Static Prompt: +0.71 Overall and +1.94 Free-form. Causal interventions prove that matched sample Memory is necessary despite near-zero attention entropy. |
| Single-pass + direct shared-S Memory, trainable P | 44 | **56.14** | 89.02 | 23.21 | Active bridge receives healthy gradients and23.75% attention but loses1.65 Overall versus the exact baseline; reject the direct shortcut. |
| Dynamic Prompt + Sparse Visual, LR3e-4 | 44 | **56.02** | 88.88 | 23.12 | High-LR control: the active branch becomes dominated by layer11, suffers an epoch2 validation collapse and trails Dynamic Prompt. Superseded by the controlled LR3e-5 result. |
| Minimal MMRL + Relation0.05 + Static Prompt20 | 44 | **55.75** | 88.94 | 22.52 | Tied with Static Prompt alone (-0.08 Overall); gains1.25 Free-form but loses1.40 Yes/No, so MMRL changes the tradeoff without a net gain. |
| Static Prompt Tuning, length20 | 44 | **55.83** | 90.33 | 21.27 | Parameter-efficiency baseline with only51,200 parameters; balanced yes/no classes, but last8 LoRA remains2.14 points stronger on Free-form. |
| Shared-S Memory with frozen P0 | 44 | **54.71** | 87.45 | 21.92 | Freezing only P loses1.43 Overall versus keep-P and makes Dynamic delta/base explode to76.8x; independent trainable P is necessary. |
| Visual Attention LoRA-r128, all24 layers | 44 | **55.45** | 86.29 | 24.58 | +20.69 Overall over Base, but broader in scope than last8-layer MMRL; treat as an upper bound rather than the formal matched baseline. |
| Visual Attention LoRA-r128, last8 layers | 44 | **53.85** | 84.24 | 23.41 | Scope-matched baseline; 6.291M parameters and only1.60 points below all24-layer LoRA. |
| Minimal shared-S Mean-Pooling MMRL + Relation0.05 | 44 | **49.41** | 82.60 | 16.18 | 7.928M parameters; clean shared-Stage1 comparison shows Relation adds+2.57 Overall. |
| Minimal MMRL + Relation0.05, fixed5x8 Rep RoPE | 44 | **47.67** | 81.02 | 14.27 | Exact position-only control; fixed spatial coordinates reduce all three metrics versus the shared-origin version. |
| Minimal shared-S Mean-Pooling MMRL, no Relation | 44 | **46.84** | 79.12 | 14.51 | Exact Relation-off control using the same Stage1 and initial MMRL state. |
| 128-slot MMRL + Relation0.05 | 44 | **47.30** | 82.57 | 11.97 | +12.53 Overall over Base, proving the method adapts, but Free-form learning is much weaker than LoRA. |
| Frozen Base | - | **34.77** | 67.34 | 2.14 | PathVQA open exact-match is extremely difficult for the original model; no training or checkpoint. |

## Dynamic Prompt Causal Interventions

| Same checkpoint inference | Overall | Yes/No | Free-form | Effect versus normal |
|---|---:|---:|---:|---|
| Normal matched Memory | **56.54** | **89.83** | **23.21** | Reference |
| Zero Dynamic residual | 49.29 | 87.18 | 11.35 | -7.25 Overall; residual branch is necessary |
| Mean residual after32-sample calibration | 43.19 | 79.80 | 6.52 | -13.35 Overall; a fixed static offset is actively harmful |
| Lag32 mismatched Memory | 48.58 | 84.18 | 12.93 | -7.96 Overall; matched sample Memory is causally necessary |

## Core Ablations

| Controlled change | Result | Conclusion |
|---|---:|---|
| No Relation, seeds 44/45 | 72.83 / 72.92 | Relation did not show a decisive SLAKE gain under this comparison. |
| Independent layer-projector initialization, seeds 44/45 | 72.68 / 72.83 | Same initialization is not strongly supported by the available mean difference. |
| Static Query | 56.69 | Input-conditioned query generation is essential in the tested configuration. |
| Naive equal-parameter Concat-MLP | 69.25 | Clearly below shared CA, but the comparison is confounded by joint normalization and scale mismatch. |
| Cross-Relation only | 72.68 | Did not exceed the clean 73.93 reference. |
| Reverse Assignment | 70.96 | Diffuse and imbalanced assignment; below reference. |
| DeepStack residual injection | 68.53 | Large regression. |
| Dynamic-query reversal family | 61.70-67.57 | Initialization fixes and competitive/dual-softmax variants did not recover the reference. |
| Text-guided slots | 70.49-73.16 | Either remained diffuse or became diverse without improving task accuracy. |

## Gate and Reproducibility

- Original same-init seed44: 73.93.
- Same nominal seed/config reproduction: 69.29, confirming historical trajectory instability.
- Removing Gate/Stage 1 and forcing `G=1`: 71.97.
- Retaining Stage 1 and the complete Gate path with `open_full_ce`: seed44 73.93; four-seed mean 72.94 +/- 0.66.
- Therefore `No gate (G=1)` is not equivalent to keeping the full training path while opening the Stage 3 data flow.
- Continuous alpha is a more stable bottleneck than Hard Concrete, but it has not demonstrated a higher multi-seed mean.

## Current Evidence Boundary

- SLAKE mixes visual VQA, knowledge questions, and two languages. Prompt Tuning outperforming MMRL suggests that SLAKE is not a pure visual-specialization benchmark.
- Learned 128-slot pooling has no stable SLAKE advantage over Mean Pooling.
- Relation, pooling, and routing claims require confirmation on another public dataset before being generalized.
- PathVQA is the primary public dataset and SLAKE is the secondary robustness dataset. The matched last8 comparison is LoRA53.85 versus minimal MMRL+Relation49.41; frozen Base is34.77. LoRA leads by4.44 points, mainly through Free-form answers.
- The all24-layer LoRA score55.45 is only1.60 points above last8 LoRA53.85, showing that most visual-only adaptation value lies in the last8 visual layers under this setup.
- Relation0.05 beats Relation0 by2.57 Overall with an image-clustered paired 95% CI of[+1.72,+3.45]. Because both runs share the exact Stage1 checkpoint and initial MMRL state, this is the first clean evidence that Relation helps on PathVQA.
- On binary questions, minimal MMRL Relation0 is strongly `no`-biased (`yes`69.11 / `no`90.88). Relation0.05 shifts this to79.68 /86.03: `yes` gains10.57 while `no` loses4.85. Relation therefore acts partly as answer calibration, not as a uniform visual-recognition gain.
- Giving the40 shared Rep Tokens fixed5x8 spatial RoPE positions lowers49.41 to47.67 despite healthy gradients and the exact same Stage1 checkpoint. Rep Tokens are not aligned to fixed image regions, so shared-origin positioning remains the supported design.
- Static Prompt Tuning reaches55.83 with only51,200 parameters, beating minimal MMRL by6.42 and last8 LoRA by1.98 Overall. Its Yes/No score90.33 is balanced across `yes`91.30 and `no`89.20, while Free-form21.27 still trails last8 LoRA23.41. This shifts the main bottleneck and next architecture toward the LLM context interface.
- The decisive MMRL+Static-Prompt combination reaches55.75, effectively identical to Static Prompt55.83. Both branches have healthy nonzero gradients, but the combination trades1.40 Yes/No points for1.25 Free-form points and still trails last8 LoRA on Free-form by0.89. This rejects practical complementarity for the current internal-ViT MMRL and supports moving directly to a dynamic multimodal LLM Prompt interface.
- Dynamic Multimodal Prompt reaches56.54/89.83/23.21 and was the strongest PathVQA seed44 point estimate before Sparse-LR stabilization. Against Static Prompt it gains0.71 Overall and1.94 Free-form while losing0.51 Yes/No; the Free-form paired shift is significant (`p=0.0020`), but the image-clustered95% CI for the Overall difference is[-0.10,+1.55].
- Pre-intervention concern: Dynamic Prompt attention over the two pooled Memory tokens hardens almost completely, with late normalized entropy0.00010 and visual mass fixed at44.375%, consistent with71/160 prompt-head pairs assigned to vision and89/160 to text.
- Causal interventions resolve that concern. Normal matched Memory beats zero residual by+7.25 Overall and lag32 mismatched Memory by+7.96, with clustered paired95% CIs[+6.34,+8.18] and[+6.99,+8.89]. A fixed mean residual falls to43.19. The method is genuinely sample-conditioned even though attention weights are nearly fixed: dynamic information is carried by current-sample Value vectors and residual direction rather than variable attention routing.
- Sparse visual layers5/11/17 with8 Rep tokens, CA128, initial residual scale0.05 and Relation0.05 reaches56.02/88.88/23.12. The branch is active and layer11 alone reaches a3.41% residual ratio, but it lowers Dynamic Prompt by0.52 Overall and0.95 Yes/No while leaving Free-form nearly unchanged. Its Free-form type macro rises to28.63 from22.40 through small how/other/when categories, which is insufficient to support the extension.
- Correction (2026-08-28): “stop this extension” was too categorical. The same run beats the original Dynamic Prompt at epoch1 by+2.01 Overall and+3.29 Free-form, then collapses in epoch2 and recovers in epoch3. Treat it as a positive architectural signal with unstable joint optimization; permit one Sparse-LR-only diagnostic at3e-5 before deciding whether to stop.
- The Sparse-LR diagnostic succeeds: validation becomes monotonic54.53 ->55.14 ->56.85 and test reaches57.51/89.62/25.35. Versus the original Dynamic Prompt, paired clustered CIs are[+0.20,+1.73] Overall and[+0.84,+3.44] Free-form; versus the exact3e-4 control they are[+0.62,+2.31] and[+0.87,+3.61]. An over-fast visual branch destabilizes joint CE optimization, but the final0.073% Sparse residual requires a same-checkpoint Sparse-off intervention before attributing the gain to inference-time visual correction rather than training-time trajectory regularization.
- Storage note: the two completed dual-path Sparse Visual checkpoints were explicitly deleted on2026-08-28; logs and prediction-level evidence remain. Its57.51 score was the numerical reference at deletion but is now superseded by the reproducible single-pass57.79 checkpoint.
- The corrected single-pass Sparse Visual baseline reaches57.79/89.77/25.77 with3.887M trainable parameters and monotonic validation55.06 ->56.21 ->57.52. It beats the direct shared-S bridge by+1.65 Overall and+2.56 Free-form; the paired clustered Overall CI[+0.92,+2.43] excludes zero. Standard one-pass Rep injection is therefore the supported PathVQA architecture and supersedes the deleted dual-path57.51 numerical reference.
- Mapping the final-anchor Rep through the frozen main Visual Merger into a third Text CA S-Memory is actively harmful despite healthy gradients, normal residual scale and23.75% stable attention mass:56.14/89.02/23.21. The direct cross-branch shortcut competes with stronger native visual/question Memories rather than solving branch conflict.
- Freezing independent P0 in the shared-S model falls further to54.71/87.45/21.92. Relative to keep-P, the clustered paired Overall CI is[-2.25,-0.65], and Dynamic delta/base grows to76.8x. The20 trainable Prompt tokens are a necessary domain anchor, not redundant Query scaffolding; do not pursue pure shared-S replacement under this design.
- Correction (2026-08-29): the preceding two shared-S conclusions apply only to the mistakenly implemented post-layer17 Rep feedback shortcut. That path had already passed through Visual CA and block17 before returning to Text CA; it was not `raw S -> frozen visual.merger -> text prompt`. The raw shared-S hypothesis remains untested. Two corrected seed44 runs are scheduled, and neither will export a conditioned Rep from any visual layer.
- The corrected raw-S tests are now complete. Keeping P20 and adding a separate raw-S CA reaches54.95/88.31/21.54, significantly below the57.79 baseline with clustered paired Overall CI[-3.67,-2.04]. The added residual is only3.95% of P, while layers11/17 move toward visual-only attention. This rules out branch death and strongly suggests cross-branch optimization interference, but only a text-side stop-gradient control can separate backward-gradient conflict from harmful forward residual content.
- Replacing P entirely with the two native `visual.merger(raw S)` tokens reaches51.64/87.33/15.91. Its Dynamic residual is2.83x the base while S remains in the3e-5 visual optimizer group; this confirms that a low-LR2-token shared bank cannot replace the independently high-LR textual domain anchor. Do not spend another full run on raw-S hard sharing.
- The asymmetric text-owned Shared-S replacement reaches56.81/88.22/25.49 on fixed epoch3 Validation, versus the exact single-pass baseline57.52/89.73/25.40. Gradient isolation and the adapter are both healthy, and Free-form is tied, but Yes/No loses1.50 points (`p=0.00148`): `yes` gains0.35 while `no` loses3.75. Visual CA is text-dominated from the first training window and ends at29%/27%/29% visual mass versus baseline68%/50%/61%, while Rep strength rises sharply and Token-Mixer entropy barely moves. This is forward semantic over-coupling and affirmative-prior amplification rather than backward gradient pollution. Stop this pure replacement form; only a bounded detached-S residual on top of an independent visual basis remains technically justified.
- The Overall tie hides substantial sample churn: versus Static Prompt, the combination fixes352 questions and breaks357, with a61.07 Prompt-or-combination oracle. MMRL therefore contributes distinct information, but an always-on shared-CE composition lacks sample-wise arbitration and lets binary calibration losses cancel Free-form gains.
- Separate binary classes confirm that MMRL is balanced rather than exploiting label bias: Yes/No accuracies are80.62/84.86, versus all24-layer LoRA83.65/89.39 and Base53.30/83.83. The all24-layer LoRA wins both classes, but this remains a broader-scope diagnostic rather than the formal matched comparison.
- PathVQA Free-form normalized exact-match is unusually harsh: Base reaches only2.14, and qualitative outputs can contain plausible pathology phrases that miss the single reference. Add semantic/error analysis as a supplement, not a replacement for the official metric.
- The in-house dataset will be reported as a single-seed internal application case and will not support the main statistical claims.
- 2026-08-30 PathVQA Full Workspace seed44：`Z32x1024 + 3个全Token CA/Self-Attention/FFN4096 Block + 独立文本/视觉共享残差头`，保留P20、Text CA256、私有视觉S8/CA128和层5/11/17单路径注入；76,896,256参数。固定epoch3 Validation **59.4504/90.6240/28.3663**，相对57.5172基线为**+1.9332 Overall、+0.8960 Yes/No、+2.9675 Free-form**；Overall聚类配对95% CI[+1.1747,+2.7132]，Free-form CI[+1.8602,+4.1721]。共享视觉残差末段约为私有Rep的5.25倍且32槽下游读取近似均匀，因此先跑seed45复现与同checkpoint分支缩放干预，再决定如何降参。
- 2026-08-30 PathVQA全模型Attention LoRA-r8 seed44：7,077,888参数，固定epoch3 Validation **59.3386/92.1920/26.5795**。与Full Workspace的Overall差仅+0.1118且配对p=0.814、CI[-0.7669,+0.9717]，统计上完全打平；但Workspace显著领先Free-form **+1.7869**，LoRA显著领先Yes/No **+1.5680**。LoRA参数仅为Workspace的9.20%，因此Workspace不能主张Overall或参数效率胜出，但其开放题优势为跨模态共享工作区保留了明确价值；下一优先级改为SLAKE seed44泛化验证，而非先跑PathVQA seed45。
- 2026-08-30 SLAKE Full Workspace seed44：固定PathVQA架构直接迁移后官方Test为**78.37**，相对Static Prompt74.40显著提升**+3.96**（p=7.65e-9），OPEN +4.29、VQA +4.43、中文+4.55，证明跨数据集性能泛化成立。但76.90M参数中50.40M来自三套Workspace Block、12.60M来自三套视觉读头、7.35M来自文本读头；Workspace在层5/11/17末段的视觉注意力达95.2%/99.5%/99.8%，下游读取Z32仍近乎均匀。当前应视为高容量教师/上界，不是最终方法；先做同checkpoint分支干预，再共享三层Block和视觉读头，最后才缩FFN/宽度或修正模态失衡。
- SLAKE三层Workspace同checkpoint路径分解已完成。单独关闭层5/11视觉写回为+0.19/-0.05，同时关闭为-0.29且均不显著；旁路层5/11 Z更新为+0.19/+0.14，同时旁路为+0.05。最关键的是，双更新旁路令Workspace Memory范数约493降至181而总分仍为78.41，证明早期Z更新只改变数值轨迹、未提供不可替代任务信息。当前证据支持以layer17-only为主结构起点，但两次早期视觉写回仍可能存在很弱的联合协作，不能声称模块完全死亡。预定跨层余弦诊断未被保存，只得到Text-reader诊断；在修复捕获链路前不得为补日志盲目重跑。
- SLAKE layer17-only `S20+Z32` seed44为**78.22**，相对`S8+Z32` 78.37是-0.14，逐题77/80互换、`p=0.873`。CLOSED下降1.79而OPEN上升0.95。视觉支路不是没工作：Rep/input由S8末窗1.42升至S20 1.83，视觉CA熵由0.36降至0.16，Workspace视觉残差/私有Rep由2.43升至2.93，并改写157道题；但Visual Block输出范数保持不变，额外查询更偏文本且Workspace Text残差被压低。结论是8个Rep不是容量瓶颈，视觉写入活跃但与文本支路不互补；取消S20+Z8组合训练，先做同checkpoint最终视觉/文本路径关闭。
- 2026-08-30 SLAKE Layer17-only Workspace seed44：仅保留第17层的私有视觉注入、Workspace更新Block和视觉读头，其他配置不变；参数由76.90M降至**34.90M**，官方Test仍为**78.37**。相对三层版本逐题互有70题独占答对，McNemar `p=1.0`，全部子组差异均不显著；训练时间减少9.42%。但第17层共享残差/私有Rep由三层版末窗1.04x升至2.43x，而原第11层为2.08x，说明17-only发生了明显补偿。当前结论是多层参数化可替代，不是层5/11无效。
- SLAKE layer17-only最终路径干预：关闭Workspace视觉写回为**78.08**（-0.29，`p=0.471`），关闭全部视觉Rep写回为**77.84**（-0.53，`p=0.108`）；关闭Workspace文本写回则显著降至**76.36**（-2.01，`p=0.000894`），同时关闭Workspace视觉/文本写回为**76.22**（-2.15，`p=0.000410`）。当前不可替代的输出路径是`Z -> Workspace Text Reader -> LLM Prompt`，不是视觉Block内的Rep写回；但Z仍读取视觉Token，因此尚不能说视觉信息无效，下一步应只切断或错配Workspace更新的视觉Memory。
- SLAKE Directional Concat Workspace seed44：单层text-Q/visual-KV CA得到Z10，分别经零初始化MLP生成显式concat的视觉10-token与LLM10-token块，总参数**12.73M**。官方Test **77.17**，相对34.90M layer17-only参考-1.19（77/102独占，`p=0.0725`），但相对Static Prompt显著+2.77（139/81，`p=0.000112`）。参数减少63.5%却无训练加速；Z槽余弦仍0.941、视觉更新/query为3.35x、文本delta/anchor为0.50，说明简化有效但共享槽仍趋同且两个写入过强。它是有价值的紧凑Pareto点，不是新的最高分主结构。
- SLAKE Directional Concat同checkpoint缩放：文本`MLP(Z)`降至0.5后为**76.03**（-1.15，26/50，`p=0.0079`），归零后为**74.26**（-2.91，38/99，`p=1.88e-7`），且OPEN/KVQA/中文分别较正常值下降4.29/3.37/3.48，证明完整文本动态写入是主要有效路径而非过强干扰。视觉`MLP(Z)`降至0.5为**77.22**、归零为**77.13**，相对77.17均仅正负0.05且`p=1.0`；即使视觉delta/anchor从28.17x归零也无净影响。结论：动态视觉写回可旁路，剩余性能差距在Z构造/槽多样性或文本变换能力，不在输出缩放。
- SLAKE Directional Concat视觉Memory错配控制：保持原图完整VLM输入不变，只将Directional CA的视觉K/V换成上一张不同图像，2,094/2,094正式样本全部审计通过。总分由**77.17降至76.41**，错配/正常独占正确10/26，McNemar `p=0.0113`；CLOSED/OPEN分别下降0.72/0.80。即便错配视觉Memory与原Memory平均余弦仍高达0.916，净损失仍显著，证明`当前图像视觉K/V -> Z -> LLM动态Prompt`存在真实但幅度有限的图像条件贡献；不能再把该方法解释为纯问题条件Prompt，也不能据此恢复已被否定的视觉动态写回。
- PathVQA Directional Text-Dynamic-Only seed44：删除无效的`Z -> visual dynamic MLP`但保留静态`S8+A_v10`视觉插入、P20/A_t10、问题Q10、层17完整视觉K/V及`Z -> LLM Prompt`，参数降至**10.63M**。固定epoch3 Validation为**59.5782/91.5520/27.6962**，相对7.08M全模型Attention LoRA-r8仅+0.2397 Overall且不显著（336/321，`p=0.585`，聚类配对CI[-0.600,+1.138]），因此只能主张统计持平；但它以少86.18%参数打平76.90M Full Workspace，并显著超过57.5172单路径基线+2.0610（382/253，`p=3.46e-7`，CI[+1.286,+2.891]），Yes/No和Free-form均显著提升。结论：数值止损线通过，新路线保留为强Pareto候选，但停止继续堆结构，下一步只做复现与问题/图像条件机制控制。
- PathVQA同checkpoint条件错配完成并通过全量审计。仅错配Directional CA的问题`Q10`时，59.5782降至**49.9441**（-9.6341，111/714，`p=1.37e-108`，图像聚类配对CI[-10.5451,-8.7203]），Free-form下降16.9751、where下降42.5428；仅错配视觉K/V时降至**52.5483**（-7.0299，151/591，`p=2.70e-62`，CI[-7.9508,-6.1191]），Yes/No下降5.28、Free-form下降8.7747。两项均保持原图、原问题和原生VLM路径不变，使用1条异源不计分prime后实现6,259/6,259正式样本错配。结论：当前方法确实依赖`当前问题Q -> 当前图像冻结特征K/V -> 动态LLM Prompt`的正确对齐，不是Static Prompt或单模态捷径；但错配比关闭更具破坏性，掉分不能直接当作各输入的独立贡献值。结合动态视觉写回归零无损，主结构应继续朝read-only vision / write-only language收缩。
- PathVQA Directional D512压缩 seed44：只将锁定结构的Directional宽度1024降为512，参数由10.63M降至**4.59M**（-56.79%，比LoRA-r8少35.13%），Validation为**58.6835/90.8480/26.6114**。相对D1024显著-0.8947（240/296，`p=0.0174`，图像聚类配对CI[-1.665,-0.127]），说明不是无损压缩；但相对LoRA-r8仅-0.6551且不显著（319/360，`p=0.1247`，CI[-1.542,+0.223]），Free-form几乎完全相同并显著领先`what`+1.84。诊断显示D512槽更趋同、视觉注意力更分散、CA更新和文本动态残差均变弱，属于容量损失而非训练坍缩。D1024保留为精度主模型，D512作为低于LoRA参数量的效率Pareto点，不立即追加D256/D768扫描。
- PathVQA Directional宽度消融已闭环。D768为**7.805M、59.5622/91.0400/28.1749**，相对D1024仅-0.016（265/266，`p=1.0`，CI[-0.763,+0.739]），以少26.54%参数实现完全等价Overall，并将`where`显著提高6.85；相对LoRA-r8 Overall统计持平，但Free-form显著+1.60、`what`显著+2.51。D256为**2.033M、57.1497/89.4720/24.9202**，相对D512显著-1.53、相对D1024显著-2.43，二分类与开放题同时下降。D256槽并未坍缩，真正失败信号是视觉注意力熵0.974近乎均匀、CA更新/query仅0.270和文本残差仅0.267。最终容量曲线为：D768-D1024平台、D512效率折中、D256性能悬崖；D768作为高性能主配置，D512作为低于LoRA参数量的效率配置，停止继续扫宽度。
- 2026-09-02 训练资源观测：PathVQA QDPT-D768 单卡训练的 AutoDL 面板峰值显存为 **25,349 MiB（24.75 GiB）**，截图时间10:58:46。该值是设备级外部监控峰值，不等同于PyTorch allocator峰值；等待用相同面板口径补充Full-Attention LoRA-r8。
- 2026-09-02 PathVQA QDPT-D768多seed复现：seed45为**58.6835/90.3360/27.1219**，seed46为**58.7634/92.2560/25.3669**；连同seed44的59.5622/91.0400/28.1749，三seed Overall为**59.0030 +/- 0.4859**，Yes/No为91.2107+/-0.9709，Free-form为26.8879+/-1.4190。seed44是偏高端点而非稳定中心；seed46体现二分类与开放题之间明显的随机种子取舍。复现并非白跑，它把主张修正为“稳定约59分、开放题方差较大”，后续必须与LoRA做同seed或多seed比较。
- 2026-09-02 PathVQA QDPT-D768 no-static-visual seed44：删除全部18个Layer17静态视觉Prompt（`S_v8+A_v10`）但保留问题Q10读取完整视觉K/V及Z到LLM动态Prompt，参数仅由7.805M降至7.787M；Validation为**58.4438/90.9440/26.0370**。相对同seed D768基线显著-1.1184（261/331，McNemar `p=0.00453`，图像聚类配对CI[-1.8938,-0.3484]）；Yes/No仅-0.096，但Free-form-2.138、where-12.469。结论：18个静态视觉Prompt整体有必要，主要补充开放/空间视觉证据；保留时应统一命名为一个18-token模块，不能再把S8和A_v10包装成两个功能不同的模块。
- 2026-09-03 PathVQA D768 direct-visual-Z concat三seed：用`[A_v10; Proj(Z10)]`取代`[S_v8; A_v10]`，seed44/45/46分别为**59.6741/57.9006/58.8273**，三seed Overall **58.8007 +/- 0.8870**，Yes/No **90.4747 +/- 0.4164**，Free-form **27.2176 +/- 1.3564**。相对原D768同seed均值Overall **-0.2023**，Yes/No -0.7360，Free-form +0.3297；参数由7.805M增至8.586M，Overall方差反而增大。诊断确认Z的视觉写入很强且Visual Block输出发生实质改变，但没有转化为稳定收益；最终结构保留轻量静态视觉校准，共享Z主要用于LLM侧动态Prompt，放弃直接视觉Z拼接。
- 论文机理结论：在当前冻结生成式MLLM中，问题条件的主要价值位于视觉编码后的证据检索与语言解释，而非视觉编码器内的特征重写。错配Q或视觉K/V会大幅掉分，证明当前问题与当前图像的条件化对齐必要；去掉静态视觉Prompt会显著损失开放/空间题，证明稳定的领域视觉校准有价值；但将同一条件Z强力写回Layer17只增加参数和seed波动而无稳定收益。因此最终采用“冻结视觉特征保留广泛证据，Q对视觉K/V做后置定向检索，Z只写入LLM Prompt”的read-only-vision/write-only-language原则；不外推为所有模型和任务都无需视觉条件写回。
- 2026-09-03 unified-V20 Layer17 seed44得到**56.43/89.44/23.52**，但该结果存在明确初始化混杂，不能解释为V20结构失败。V20范数仅0.6430->0.6498，旧S8/A10同样几乎不变，train loss也基本一致；真正差异在step0已经出现：纯问题query norm由5.464降至5.151，说明视觉Prompt从18行改成20行推进了全局RNG并重置了后续问题投影/Directional CA。层位实验暂停，必须先隔离模块初始化随机数，再重跑Layer17统一前缀控制。
- 2026-09-03 unified-V20 RNG控制复跑得到**58.5237/90.6880/26.4518**，较未隔离初始化版本回升2.0946 Overall，确认初始化漂移解释了原始跌幅的大部分；但相对严格同初始化的旧`S8@3e-5+A_v10@1e-4` seed44仍低**1.0385 Overall**（251/316，McNemar `p=0.00714`，聚类配对CI[-1.7844,-0.2075]），差距集中于Free-form -1.7230（`p=0.00502`），Yes/No -0.352不显著。结论修正为：初始化是主要混杂但不是全部原因；统一V20仍存在真实优化劣势，按停止规则最终恢复旧8+10双速率参数化，V20只保留为负消融。
- 2026-09-03 Layer18-only与共享Layer17+18+19均已完成3-epoch训练并保存完整checkpoint，但评估加载器误取`static_visual_prompt_tokens=0`而忽略正确的`private_visual_prompt_tokens=8`，导致推理前报错；这是统一V20支持引入的反序列化回归，不是模型失败。两个checkpoint原地补评估，禁止重训；当前尚无分数。
- 2026-09-04 PathVQA层位敏感性闭环：Layer18-only为**58.3959/91.3280/25.5584**，相对Layer17基线Overall -1.1663（239/312，`p=0.00213`，聚类配对CI[-1.9252,-0.4212]），损失集中于Free-form -2.6165。共享Layer17+18+19为**58.3799/91.4560/25.3989**，相对Layer17 Overall -1.1823（246/320，`p=0.00212`，CI[-1.9729,-0.3846]），Free-form -2.7760、where -8.5575。多层与Layer18总体完全打平（-0.016，290/291，`p=1.0`），且where再低5.379。最终固定Layer17-only，不再扫描层数；结论是当前架构存在显著经验层位敏感性，不宣称Layer17具有普遍理论唯一性。
- 2026-09-04 PathVQA Full-Attention LoRA-r8多seed复现：seed45为**59.2427/91.4560/27.1219**，seed46为**59.2107/91.5200/26.9943**；连同seed44后，LoRA三seed Overall为**59.2640 +/- 0.0666**，Yes/No为91.7227+/-0.4077，Free-form为26.8986+/-0.2836。QDPT-D768对应均值为59.0030/91.2107/26.8879，因此QDPT减LoRA仅为**-0.2610/-0.5120/-0.0107**，应表述为性能持平而非胜出；LoRA更稳定且参数少10.27%，QDPT则在已有同seed运行中训练约快2.29倍，并保留显式问题引导视觉证据路径。seed44的QDPT开放题优势没有稳定复现为多seed均值优势。
- 2026-09-04 PathVQA D768 learned-static-query控制：把当前问题生成的Q10替换为等量可学习静态Query后，Validation降至**57.1817/89.6000/24.8564**，相对同seed问题引导版Overall **-2.3806**（205/354，McNemar `p=3.05e-10`，图像簇配对CI[-3.1377,-1.6077]），Free-form -3.3184、where -12.2249。分支梯度和CA更新均正常，但末段槽余弦升至0.9336，表明静态Query学成强但同质的通用视觉摘要。结论：当前问题条件化Q是QDPT不可替代的核心机制，不是普通learned-query增加参数即可复现；该消融无需追加seed。
- 2026-09-04 SLAKE最终QDPT-D768三seed：seed44/45/46 Overall为**77.65/76.70/76.74**，三seed **77.03 +/- 0.54**；CLOSED 83.53+/-0.80、OPEN 72.71+/-0.36、KVQA 61.30+/-2.49、VQA 79.33+/-0.28。固定PathVQA架构与超参数直接迁移，三次均完整训练并只在epoch3评估官方Test，证明约77分的跨数据集泛化成立；波动主要来自KVQA。相对Static Prompt seed44高3.25，较76.90M Full Workspace seed44低0.72，但仅用7.805M参数。2026-09-05误启动的同配置seed44副本已人工中止，无有效结果且禁止续跑。
- 2026-09-05 SLAKE Full-Attention LoRA-r8三seed：seed44/45/46 Overall为**81.95/81.57/81.95**，均值**81.82 +/- 0.22**，以7.078M参数稳定超过QDPT-D768的77.03+/-0.54。QDPT同seed低4.30/4.87/5.21分，逐题McNemar均`p<2e-10`；均值差在CLOSED/OPEN/KVQA/VQA分别为-3.47/-5.67/-9.11/-4.16，最大短板是知识型与开放生成，不是单纯二分类校准。SLAKE明确否定“QDPT跨数据集打平LoRA”：QDPT参数还多10.27%，仅保留训练约快1.53x、TTFT较低和TPOT约快1.51x的实现效率优势，论文必须改写为机制与准确率-效率权衡，不能宣称普遍替代LoRA。
- 2026-09-07 DRAPE文献碰撞结论：DRAPE（arXiv:2605.10765）是当前最接近且完成度最高的Related Work。其“指令来源Query -> 当前视觉K/V -> Cross-Attention -> 实例级LLM Soft Prompt”与QDPT核心生成器高度重合，因此QDPT不得宣称首次提出跨模态动态Prompt、文本Query/视觉K-V或模态不对称思想。两者仍有实质边界：DRAPE面向多模态持续指令微调，训练共享视觉projector、每任务保存生成器并依赖CLIP路由和null-space保护；QDPT面向单领域医学VQA，冻结视觉编码器、visual merger/projector和LLM，读取Layer17内部视觉证据，以静态领域锚点和动态样本证据共同适配，并提供逐样本错配与视觉写回干预。正文将DRAPE作为首要技术近邻先肯定后区分，不把其CoIN/UCIT分数与PathVQA/SLAKE直接排名。
- DRAPE带来的实验修正：视觉K/V错配只能证明错误证据有害，不能严格证明视觉Cross-Attention优于纯问题条件Prompt，因此`question-only / w/o visual CA`由审稿后候补提升为必做重训。现有Static Prompt、learned static query、D256-D1024宽度曲线可直接对应DRAPE的核心消融；另使用现有checkpoint补充Prompt t-SNE、同图不同问题的Prompt-to-image注意力图和成功/失败案例。路由、null-space、BWT和持续学习数据集不适用于QDPT，不照搬。
- QDPT用途的最终表述：方法不是通过修改骨干补充新的医学知识，而是在完全冻结MLLM已编码的视觉信息中，根据当前问题检索相关证据，并把证据转换成LLM可消费的动态Prompt。Static Prompt只表达领域级先验，QDPT增加样本级证据；其价值由相对Static Prompt的增益、learned-query退化、图文错配、未来question-only控制和视觉写回关闭共同支撑，而不是由是否普遍击败LoRA定义。
- 2026-09-07 CoTBox-TTT文献结论：CoTBox-TTT（arXiv:2511.12446v1）是目前最贴近QDPT医学VQA任务与证据选择叙事的工作。它冻结VisCoT和回答VLM，仅以24-token Evidence Prompt和32-token Answer Prompt在每个测试样本上优化20轮，通过框定位、裁剪重编码与EMA Teacher改善VQA-RAD、SLAKE和PathVQA。它支持“冻结VLM可能已保留证据，适配重点在问题相关证据选择”的研究动机，也可反衬QDPT无需外部定位器、无需测试时反向传播和重复视觉编码的单次前向优势。
- CoTBox-TTT比较边界：其方法属于无标签Test-Time Training而非训练期条件Prompt生成；使用不同骨干，PathVQA/SLAKE开放题报告关键词Recall，SLAKE设置与当前全语言官方评估不一致，并且没有Overall、多seed、显著性或公开代码。因此它可以进入核心Related Work和独立原协议文献表，但不能进入QDPT同协议主结果表，也不计入3至4个可公平分数对比基线的数量。其cross-view公式实际是两个同视图Teacher-Student损失之和，论文叙事和公开涨幅在复现前只作参考。
- 2026-09-07 PathVQA question-only / w/o visual CA seed44：保持同初始化、Q10、P20/A_t10、Layer17静态视觉Prompt和文本写入头，只将`Z=Q+CA(Q,V,V)`改为`Z=Q`；Validation为**57.6290/89.7280/25.6222**。相对完整QDPT-D768 seed44显著下降**1.9332 Overall**（237/358，McNemar `p=7.98e-7`，图像簇配对95% CI[-2.7582,-1.1009]），Yes/No -1.3120、Free-form -2.5526，`where`-9.7800。剩余问题Prompt支路训练健康，视觉CA相关诊断严格为0。结论：问题条件Prompt本身有效，但正确视觉K/V读取额外提供稳定且尤其重要的空间证据；结合视觉K/V错配-7.03，现有证据形成“关闭会降、错配大降、正确对齐最佳”的机制闭环，保留Directional Visual CA且不追加该消融seed。
- 2026-09-07 Electrical QDPT-D768首次启动失败：CPU测试通过后，私有训练数据的8个JSON路径以tuple传给只识别list的公共数据管线，`normalize_json_paths()`在首个batch前报`os.fspath(tuple)`类型错误；无训练、checkpoint或分数，不能解释为模型失败。修复同时令`normalize_json_paths()`和`load_jsons()`支持list/tuple多路径输入并增加双JSON来源回归测试；保持原实验名与配置原样重跑。
- Electrical QDPT第二次启动仍在训练前失败：JSON tuple修复后，4个图片根目录tuple进入同样只识别list的`build_image_mapping()`，最终触发`os.path.join(tuple, image_file)`。仍无训练或有效结果。完整修复将图片根目录也统一支持list/tuple，并要求在再次启动前使用真实8个JSON和4个目录完成无模型路径解析预检。
## GRASP Reproduction Audit

- 2026-09-08：初版PathVQA GRASP近似复现为**45.0871 Overall /82.9120 Yes-No /7.3708 Free-form**，2.633M参数。分支有梯度但Entmax末段零权重率为0、归一化熵0.9798，退化为近均匀区域平均；3轮后损失仍下降且Prompt范数仅2.03增至2.08。事后代码审计确认Prompt被放在完整chat开头而非视觉Token段，查询也混入chat模板而非纯问题Token，因此该结果只记录为初版实现失败，不能作为GRASP公平基线或架构否定。当前容器没有SLAKE GRASP结果产物，不得误记为已完成。
## 2026-09-08 PathVQA QDPT-D768 10-epoch marathon

- 10-epoch线性调度下，epoch3-10 Overall依次为56.4467、57.2456、58.6675、58.7794、57.4852、57.1817、57.3894、57.1657；峰值出现在epoch6。
- epoch6峰值58.7794仍比原3-epoch seed44的59.5622低0.7828，epoch10低2.3965。训练loss继续下降而Validation不再改善，说明追加训练预算没有转化为泛化收益。
- 结论：保留原3-epoch线性调度，不继续QDPT长程训练，也不在当前收尾阶段做学习率扫参。曲线见`figures/qdpt_d768_marathon_curve.svg`。

## 2026-09-09 GRASP Prompt顺序错误记录

- 修正版查询但错误Prompt顺序的PathVQA GRASP为**40.7254 Overall /74.91 Yes-No /6.64 Free-form**。纯问题Token编码符合论文，但实现成了`[Visual, Prompt, Question]`；论文Eq.(6-7)明确要求`[Prompt, Visual, Question]`。因果LLM中两者不等价，本结果只作为工程负记录，不进入主表，也不能否定GRASP。下一次只修正Prompt到视觉段之前，其余配置不动。

## 2026-09-09 GRASP正式顺序近似复现

- `pathvqa_grasp_reimpl_paper_order_n4_h512_seed44`按论文顺序实现`[Prompt, Visual, Question]`后，PathVQA Validation为**39.7508 Overall /75.3600 Yes-No /4.2438 Free-form**，图像簇95% CI[38.5286,40.9129]。Entmax已经形成稀疏区域选择且原型/投影梯度正常，因此低分不是分支死亡或残留位置错误；单个空间原型混合Prompt在当前生成式医学VQA协议下表达能力不足，尤其无法支持开放回答。该结果可作为明确标注的独立统一协议复现，但不能外推否定原论文20-epoch遥感设置。当前项目停止GRASP调参和SLAKE迁移，转向CoCoOp-style与Q-Former-style经典动态Prompt基线。

## 2026-09-09 CoCoOp-style经典动态Prompt基线

- `pathvqa_cocoop_style_p20_h160_seed44_20260909`以冻结post-merger视觉Token均值、`2560->160->2560` Meta-Net和P20实现图像条件Prompt，共873,120参数。PathVQA Validation为**57.4053 Overall /89.8560 Yes-No /25.0479 Free-form**，图像簇95% CI[55.9473,58.7765]。它比Static Prompt epoch3约高2.54分，但比同seed QDPT-D768低2.16、比Sandwich低3.37；`where`仅57.70，对应QDPT72.62和Sandwich76.04。Meta-Net末段梯度稳定约0.999，动态偏置达到静态Prompt范数的18%-23%，排除分支死亡或被P20压制。结论是图像条件化本身有效且极具参数效率，但全局图像均值无法替代问题Q对视觉K/V的定向证据检索。

## 2026-09-10 QDPT因果位置与静态视觉基线

- Sandwich `[P20; Visual; Z10; Question]`为**60.7765**，显著优于全放视觉后`[Visual; P20; Z10; Question]`的**59.2587**和反向Sandwich `[Z10; Visual; P20; Question]`的**58.1243**。最有效的分工是静态领域先验在视觉前、问题条件化证据在视觉后且靠近问题；收益不是把任意Prompt放到视觉后即可获得。
- Static Visual Layer17 V20仅得**35.9482/68.7040/3.2865**，20,480参数；Dual Static V20+P20为**54.6253/88.3840/20.9636**，71,680参数，与Static LLM Prompt约54.87基本持平。视觉Prompt单独几乎不能完成生成式任务，双侧静态Prompt也不能复现QDPT增益，进一步确认关键贡献来自问题引导的视觉证据检索和动态LLM Prompt，而不是额外Prompt容量。

## 2026-09-10 QDPT-Lite R256输出头负结果

- `pathvqa_qdpt_lite_d768_r256_question_q10_l17_p20_s8_av10_sandwich_seed44_20260910`只把Dense Sandwich的文本输出头从`768->768->2560`压缩为`768->256->2560`，参数由7.805M降至6.101M（-21.84%），但Validation降至**57.4213/90.7840/24.1544**，较60.7765 Dense基线下降3.3552，远超1分止损线；`where`下降17.36。CA和动态残差保持活跃，失败是LLM空间表达瓶颈而非分支死亡。拒绝R256，不跑R160或更多seed，永久保留Dense D768 Sandwich为最终方法。
## 2026-09-10 Final Dense Sandwich seed sensitivity

- PathVQA Dense D768 Sandwich seed45 Validation is **57.2935/90.6880/23.9949**, versus seed44 **60.7765/92.7360/28.9087**, despite identical architecture,7,805,184 parameters, data seed42 and training protocol.
- The3.4830-point Overall gap is accompanied by an early and persistent lower-scale optimization path: final P20, text-anchor and Workspace norms are574.94/471.84/35.50 for seed45 versus767.82/544.87/46.51 for seed44. Seed45 also has more diffuse final visual attention entropy0.6467 versus0.5179 and roughly4.2x the final sparse-visual gradient, while mismatch audits remain zero.
- Treat this as initialization sensitivity of the soft-Prompt/Workspace optimization, not configuration drift or a dead branch. Use the completed three-seed mean +/- standard deviation as the primary paper result; label60.7765 only as the best seed and discuss sensitivity explicitly in Analysis/Limitations. Seed46 is pending in the final suite.

## 2026-09-10 Final Dense Sandwich suite complete

- PathVQA已全部完成。Validation seeds44/45/46为60.7765/57.2935/59.3865，三seed **59.1522 +/- 1.7528**；Test为60.4554/56.8983/59.2945，三seed **58.8827 +/- 1.8141**。Test与Validation保持相同seed排序，初始化敏感性主要体现在Free-form和`where`。
- SLAKE最终Sandwich seeds44/45/46 Test为**76.74/76.65/77.46**，三seed **76.95 +/- 0.44**；CLOSED/OPEN均值84.01/72.26，KVQA/VQA均值62.17/79.11，EN/ZH均值77.51/76.38。相对旧非Sandwich均值77.03几乎不变(-0.08)，说明因果位置收益集中在PathVQA，未迁移为SLAKE准确率增益。
- 最终套件8/8全部完成。PathVQA mean Validation与LoRA-r8约持平，但SLAKE仍低LoRA-r8均值4.87分且参数更多；论文必须表述为任务相关的准确率-适配范式权衡，不宣称普遍击败LoRA。
## 2026-09-11 Electrical Dense Sandwich seed47 interrupted

- 电气最终Dense D768 Sandwich seed47只运行到121/1875 steps（约6.5%），无epoch3 checkpoint、train report或私有holdout summary，因此没有可报告分数。已有loss与各分支诊断正常且无Python/CUDA traceback，暂记为外部中断，不解释为模型失败；服务器稳定后原配置重跑。
## 2026-09-11 Static Prompt P20多seed稳定性

- PathVQA Static Prompt P20 seeds44/45/46 Validation为54.8650/55.0567/55.3124，Overall **55.0780 +/- 0.2244**，range0.4474；Yes/No **88.9493 +/- 0.5509**，Free-form **21.3040 +/- 0.9117**。Overall未达到预注册的std0.5或range1.0触发线，因此不补CoCoOp seeds45/46。
- 结果不支持“Prompt方法普遍高度seed敏感”的强主张。Static Prompt aggregate稳定，QDPT Sandwich的1.7528 Overall std应诚实描述为当前复杂条件检索/Prompt路径的稳定性代价；稳定性表仍可用于对比LoRA、Static Prompt和QDPT，但不能替QDPT消解责任。
## 2026-09-11 CoCoOp-style多seed稳定性

- PathVQA CoCoOp-style P20/H160 seeds44/45/46 Validation为57.4053/56.3988/55.1366，Overall **56.3136 +/- 1.1367**，range2.2687；Yes/No **89.3547 +/- 0.5903**，Free-form **23.3674 +/- 1.6913**。最佳seed比均值高1.0917分。
- 同协议Overall std呈LoRA-r8 0.0666、Static Prompt0.2244、CoCoOp-style1.1367、QDPT Sandwich1.7528的递增梯度。结果支持“当前冻结生成式VLM中的条件动态Prompt比静态Prompt和LoRA更具初始化敏感性”，但不推广为所有Prompt方法的普遍定律。论文加入专门稳定性表，并继续以多seed均值而非最佳seed作为主结论。

## 2026-09-12 电气数据集最终对比

- 同一私有固定holdout、seed47/data seed42和三epoch协议下，Static Prompt P20、CoCoOp-style P20/H160、QDPT Dense D768 Sandwich分别为 **70.06/70.88/71.91**，均评估954条并跳过18条。QDPT比Static、CoCoOp和已有LoRA-r8 70.69分别高 **1.85/1.03/1.22**，但目前仅有总分，不能宣称统计显著。
- 该数据集以看图判别和封闭选择为主，恰好匹配QDPT“问题Q从冻结视觉K/V中检索证据，再生成LLM侧动态Prompt”的归纳偏置。应将结果解释为视觉证据选择型任务上的适配优势，而非QDPT普遍优于LoRA；封闭答案空间、答案先验和较低的语言生成/推理负担都可能放大该优势。结合PathVQA近似持平和SLAKE明显落后LoRA，论文结论固定为Prompt空间与权重空间适配具有不同任务偏好。

## 2026-09-13 PathVQA效率补全与统一V20 Sandwich

- PathVQA三seed Validation计时：最终QDPT Sandwich TTFT/TPOT均值为 **0.052451s/0.018487s-token**，Full-Attention LoRA-r8为 **0.057551s/0.030364s-token**；QDPT观测值分别低8.86%和39.12%。仅在确认硬件和软件条件匹配后作受控速度主张。
- RNG控制的统一V20 Sandwich seed44显示约 **55.70 Overall**，相对最终`S8+A_v10` Sandwich60.7765约低5.08，也比统一V20非-Sandwich58.5237低约2.82。Sandwich对双速率8+10有益、对统一V20反而有害，说明视觉Prompt参数化与LLM因果位置存在强优化交互；保留8+10。当前只掌握显示精度总分，精确分项和诊断待从服务器summary补齐。

## 2026-09-13 GRASP-Qwen第一次救援

- `pathvqa_grasp_qwen_adapted_embedding_init_dual_lr_n4_h512_seed44`将四个Prompt原型改为Qwen词嵌入行初始化，并使用Prompt LR0.3、路由投影LR1e-4；其余GRASP结构与三轮协议不变。用户报告PathVQA Validation约 **42.40 Overall**，比正式顺序复现39.7508高约2.65，但仍比Static Prompt54.8650低约12.47。由此确认Prompt尺度失配存在但不是主因；下一步固定该适配配置，优先隔离范数约35.8的二维位置编码是否压过真实视觉块语义。精确分项、诊断和路径待补。
- 第二步移除固定二维位置编码后约 **43.92 Overall**，再提高约1.52，累计比39.7508高约4.17。位置编码确有负面影响但不是主因；剩余主要疑点转向“四区域经静态原型凸组合后仅输出一个Prompt Token”的信息与容量瓶颈。
- 精确结果为42.4029/76.2240/8.6790和43.9208/79.0400/8.9024。去位置编码的+1.5179几乎全来自Yes/No +2.8160，Free-form仅+0.2234；它降低了晚期路由稀疏度但没有修复开放生成。无位置版最终Prompt范数91.17、原型范数174.45，尺度不足已排除；训练loss仍按epoch下降16.54->13.25->12.46，下一步应先评估现有epoch1/2检查点确认Validation趋势，再决定长程训练或多Prompt容量改造。
- 无位置版现有epoch1/2/3 Validation为 **42.1793/43.4414/43.9208 Overall**、77.6320/78.5280/79.0400 Yes-No、6.8283/8.4556/8.9024 Free-form，确认三轮内仍在改善，但Overall单轮增益已从+1.2621缩至+0.4794。应先从头执行更长scheduler-horizon的收敛实验，不可直接续训已衰减到零学习率的epoch3；趋势支持欠训练存在，却不足以证明长训能追回与Static Prompt约10.95分差距。
- 10-epoch长程控制在epoch2发生数值发散并于约epoch5.82人工停止：epoch2 loss日志出现122,678量级，随后loss被记录为0，Prompt/原型/路由及梯度诊断全部NaN。原因是10轮scheduler让Prompt LR0.3维持高位远长于三轮版；该运行没有产生有效长训性能结论，epoch2以后检查点不得评估或使用。

## 2026-09-14 Sandwich Learned Query容量匹配对照

- `pathvqa_qdpt_d768_learned_q10_l17_p20_s8_av10_sandwich_seed44`得到约 **59.05 Overall /90.88 Yes-No /27.31 Free-form**。它与最终问题引导Sandwich严格同为7,805,184参数、同seed44、同视觉K/V、同Prompt位置和训练协议，只把问题生成的Q10替换为等量可学习静态Q10。
- 相对问题引导Sandwich的60.7765/92.7360/28.9087，约下降 **1.73/1.86/1.60**。因此最终收益不能解释为单纯增加Query参数或通用learned-query视觉汇聚；当前问题条件确实提供了额外价值。该结果仍是单seed机制消融，正文不得写成跨seed稳定优势。精确未舍入值、配对统计、诊断和唯一输出路径待从服务器summary补齐。

## 2026-09-14 Prompt位置控制多seed更正

- 全放视觉后 `[Visual; P20; Z10; Question]` seeds44/45/46为59.2587/58.4119/59.2267，均值 **58.9658 +/- 0.4799**；反向Sandwich `[Z10; Visual; P20; Question]`为58.1243/58.4119/59.0989，均值 **58.5450 +/- 0.5008**；最终Sandwich沿用未舍入summary统计为 **59.1522 +/- 1.7528**。
- 相对最终Sandwich，同seed差值分别为全放视觉后-1.5178/+1.1184/-0.1598，反向-2.6522/+1.1184/-0.2876。seed44的位置优势没有稳定复现，三种顺序均值接近，且Sandwich方差最大。旧有“位置机制已经闭环、Sandwich稳定最优”的表述作废；只能说位置会影响优化轨迹，其方向依赖初始化。
- 不据此更换最终结构：Sandwich是在补充多seed结果前按seed44 Validation选定并冻结，正式PathVQA Test与SLAKE均已完成。论文保留其主模型身份，但位置消融必须报告三seed并降级为稳定性限制，不再用因果可见性解释承担核心创新证据。

## 2026-09-14 PathVQA基线Test

- Static Prompt P20 seeds44/45/46 Test Overall为 **55.8268/55.9161/56.4965**，均值 **56.0798 +/- 0.3636**；CoCoOp-style为 **57.7467/57.0323/56.0798**，均值 **56.9529 +/- 0.8363**。两组均已完整生成summary。
- Full-Attention LoRA-r8 seed44/45为 **59.6815/59.6369**，两seed暂均值 **59.6592 +/- 0.0315**；seed46只有评估日志而没有summary，当前记为未完成，禁止用两seed均值冒充最终三seed结果。QDPT Sandwich既有Test均值为 **58.8827 +/- 1.8141**，最终与LoRA的比较待补seed46。
- 补评更正：LoRA-r8 seed46 PathVQA Test已完成，显示结果 **59.67 Overall /91.6716 Yes-No /27.61 Free-form**，聚类95% CI[58.29,61.09]；TTFT0.055708s、TPOT0.030822s/token。三seed Overall为59.6815/59.6369/59.67，按显示精度约 **59.6628 +/-0.0232**，比QDPT Sandwich Test均值58.8827高约0.78分。上一条“seed46未完成”状态作废，最终精确统计应从summary读取未舍入值。

## 2026-09-14 Learned Query多seed与受控吞吐

- Learned Query容量匹配对照seeds44/45/46 Validation为 **59.0510/57.7249/58.1882**，均值 **58.3214 +/-0.6730**。相对问题引导QDPT同seed分别-1.7255/+0.4314/-1.1983，平均低 **0.8308**；问题条件化平均有益且两seed胜出，但seed45反转，不能宣称逐seed稳定机制优势。
- RTX5090公平短测中，QDPT和LoRA均用microbatch1/累积32、相同3,200样本和1,202,879视觉Token，20步预热后计时100个optimizer steps。QDPT为438.07s、7.3048 samples/s、峰值allocated15.805GiB；LoRA为824.08s、3.8831 samples/s、19.317GiB。QDPT训练吞吐为 **1.881x**，峰值allocated显存低 **3.512GiB/18.18%**。三轮2.245h/4.223h只能标注为纯训练线性外推，不是完整实测时间。

## 2026-09-21 QDPT seed44/45无训练模块交换

- PathVQA Validation上，`P20_45+rest_44`与`P20_44+rest_45`分别为**54.2898/55.0727 Overall**，相对各自receiver下降**6.4867/2.2208**；`A_t10_45+rest_44`与`A_t10_44+rest_45`分别为**53.0276/49.3849**，下降**7.7488/7.9086**。四项均为配对显著负效应，Anchor双向交换尤其严重，where最多下降32.27分。
- 较强seed44的P20或Anchor移入seed45都不能提升其性能，说明终点参数不是可独立替换的“好模块”；当前seed方差主要表现为P20、文本Anchor与动态生成器之间的seed特异强共适应。该结果不能将方差归咎于单个Prompt张量，也不能把交换模型作为性能方案。`P20_44+rest_45`的where仍提高3.18，提示seed44 P20含部分可迁移空间偏置，但总体兼容性损失更大。
- 本轮尚未包含后来加入的`Visual18`双向交换；它仍需单独运行，以判断Layer17静态视觉Prompt是否也参与这种跨seed共适应。

## 2026-09-22 Visual18双向交换续补

- 本条明确续补上一条记录，不修改旧四项结果。`Visual18_45+rest_44`为**60.4729 Overall**，相对receiver44仅-0.3036，Yes/No +0.0640、Free-form -0.6701，配对95% CI[-0.5578,-0.0474]、McNemar p=0.0271；`Visual18_44+rest_45`为**57.0858**，相对receiver45仅-0.2077，Yes/No -0.0320、Free-form -0.3829，CI[-0.5212,+0.0960]、p=0.2082。
- Visual18双向平均绝对损失仅**0.2556**，而P20与文本Anchor分别为4.3537和7.8287；交换后seed间差距仍保留原差距约97%。因此Layer17完整`S8+A_v10`视觉Prompt具有很强跨seed可移植性，可排除为当前方差的主要来源。后续优先检查LLM侧P20、文本Anchor、动态生成器的初始化与联合优化轨迹，不优先重构轻量视觉Prompt。
- 边界：该实验只排除了保存的Visual18终点张量是主因，不能推出所有视觉适配均无关；P20/Anchor的大幅交换损失证明文本侧强共适应，但仍不能把方差唯一归因于其中某一张量。

## 2026-09-22 冻结同seed Static P20稳定化控制（负结果，路线关闭）

- seed45在加载同seed独立Static P20 epoch3并冻结P20、仅重新训练Visual18/A_t10/完整动态分支后，PathVQA Validation为 **55.0248 Overall /89.8880 Yes-No /20.2616 Free-form**，较原QDPT seed45下降 **2.2687/0.8000/3.7333**；Overall又与独立Static P20 seed45的55.0567几乎相同。说明当前冻结P20方案使动态分支未能恢复QDPT增益，不满足最多下降0.30分的止损线。
- seed44因旧Static Prompt checkpoint没有保存seed元数据，在训练前被严格加载检查拒绝，报`checkpoint=None model=44`，无分数。这是旧checkpoint兼容问题而非训练发散。鉴于seed45已构成充分的性能否决证据，本路线直接关闭：不修兼容逻辑，不补跑seed44/46。单seed不能回答方差是否下降，但足以否定“预训练并冻结P20可在基本不扣分下稳定QDPT”；当前增益依赖P20、A_t与条件分支的联合适配。

## 2026-09-22 动态分支晚启动10%控制（方差降低但均值崩塌，路线关闭）

- 晚启动seed45/44 PathVQA Validation Overall为 **57.8048/57.2136**。相对原同seed QDPT，seed45 **+0.5113**，但seed44 **-3.5629**；两seed均值由59.0350降至 **57.5092 (-1.5258)**。seed差距由3.4830缩至 **0.5912**（缩小83.03%），主要来自压低强seed，不是合格的稳定性改进。
- Free-form两seed均值由26.4518降至 **25.1595 (-1.2923)**，未达到预注册25.9518下限；seed44为24.5692，较原值下降4.3395。seed45确实回升且通过首轮门槛，但最终两seed均值与Free-form门槛均失败，因此不补seed46、不扫启动比例、不评估Test。
- 机制上，这说明静态与动态分支同时起跑确实会影响seed依赖的优化轨迹：延迟动态分支能救弱seed45，却会破坏强seed44。它是稳定性来源之一但不是可直接采用的解决方案；固定10%硬切换被否决。边界审计的精确loss、梯度、残差比与注意力熵仍待从服务器`dynamic_late_start_audit.jsonl`提取。

## 2026-09-23 V0 三层视觉选择＋问题偏移 seed44

- `pathvqa_v0_visual_selection_offset_seed44` 在完整 PathVQA Validation（6,259题/832图像簇）、data seed42、3 epochs、固定epoch3取得 **55.6479 Overall /89.6640 Yes-No /显示21.73 Free-form**，聚类95% CI **[54.17,57.08]**。可训练参数 **2,356,675**，约为旧Dense Sandwich QDPT的30.19%；没有旧动态生成器/Z10，也未跑Test或其他seed。输出根目录：`pathvqa/outputs/visual_selection_offset/pathvqa_v0_visual_selection_offset_seed44_20260923`。
- 同seed同Validation协议，V0较Static P20 **+0.7829**，但较CoCoOp-style P20/H160 **-1.7574**、LoRA-r8 **-3.6907**、Dense Sandwich QDPT **-5.1286**。说明首版可运行且较纯静态P20有小幅收益，尚不足以主张相对更强轻量条件方法的参数/性能优势。当前只有单seed，不能判断稳定性；首批偏移比例、分支梯度、三层地图及层权重的数值待从服务器审计文件提取后再解释机制。

### 2026-09-23 V0诊断续补（用户提供日志，无新实验）

- 用户补充首批审计、93条训练诊断的摘要及训练报告；未独立读取服务器原始文件。训练6,164.61s、3 epochs、loss12.6862；各分支有有限非零梯度，深层地图明显偏离均匀，不支持“数值炸了/分支全死”的判断。成绩仍为55.6479 Overall，不新增评估结果。
- 末10条均值condition_rms0.594963、down_rms0.037482，二者均值比约15.87；offset/question RMS比0.681297。地图5/11/17熵均值0.980851/0.907977/0.811040，层权重0.167730/0.549122/0.283148。非均匀不等于正确定位，范数差不等于因果证明。
- 待证假设：视觉条件在加式ReLU瓶颈中主导激活，可能使问题词得到近似公共偏移，削弱token条件交互。先看词间激活/偏移差异和已训练checkpoint的配对推理干预，再决定是否值得单因素补救；不据此直接加层、扩宽、改学习率或续训。首批与轨迹梯度的聚合/裁剪口径未核实，不能直接比较量级。

### 2026-09-23 V0 seed44 epoch3只读诊断首次启动失败

- 目标`pathvqa_v0_seed44_epoch3_diagnostic`在脚本导入阶段因`from train.data_pipeline`报`ModuleNotFoundError`，尚未加载模型、运行128条前向诊断或`offset_off`/`condition_off`完整PathVQA Validation；无新Overall、分项分数或配对CI。未训练、未改checkpoint、未跑Test或其他seed。失败日志位于V0的`diagnostics/`独立输出目录，首次脚本未打印精确目录名，待用户确认；原V0成绩55.6479不变。已修正导入，待同范围重跑；这次失败不构成结构优劣证据。

### 2026-09-23 V0只读诊断在问题mask一致性审计处停止

- 修复导入后，目标成功加载原seed44 epoch3 checkpoint并重新核对2,356,675参数契约，但在首个命中样本`pathvqa:validation:756`发现训练问题token为`[12555,1558,419,2168,1473,30]`、推理prefill为`[12555,1558,419,2168,1473]`，推理少了末尾问号token。原因是现有推理fallback只保留完整字符offset落在原问题内的token，边界token可能跨越问题后的换行而被整体排除。
- 按预注册停止条件，没有继续128条统计，也没有运行`offset_off`或`condition_off`完整Validation；因此无新分数、独占正确数或配对CI，不能据此判断公共偏移退化。原55.6479应标记为旧推理mask实现下的历史结果，不能再视为训练/推理语义完全一致的干净V0基线。
- checkpoint未被修改，完整图文仍进入冻结基座；错误只影响V0用于生成条件地图/摘要的真实问题范围及偏移注入位置。当前不重训、不加Norm/gate、不改学习率。若继续，最小正确顺序是先修边界mask，再用同一checkpoint只重跑正常Validation基线，之后才决定是否恢复两项干预。输出：`pathvqa/outputs/visual_selection_offset/diagnostics/pathvqa_v0_seed44_epoch3_diagnostic_20260923_1`。
- 已实现边界修复：推理选择所有与原问题字符范围相交的token，并强制最终token ID序列与训练问题token完全一致；新增`pathvqa_v0_seed44_mask_fixed_validation`，只重跑同checkpoint正常Validation并与旧预测配对。新分数尚未产生，这不是干预结果或重训授权。

### 2026-09-23 V0问题mask修复v1在warmup停止

- v1恢复了末尾边界位置，但错误要求完整prompt中的边界token ID等于独立问题ID。实际warmup中训练末尾为问号ID30，推理把问号与后续换行上下文化为ID5267，因此在计分前失败；无新Validation分数或配对结果，也未运行干预、训练、Test或其他seed。
- v2改为分离“条件来源”和“写入位置”：条件分支读取独立分词的真实问题ID以匹配训练，偏移写入完整prefill中与问题重叠的位置；两侧数量必须一致。完整prompt和解码不变。下一步仍只是同checkpoint的修复后正常Validation，不据此重训。

### 2026-09-23 V0 mask修复v2正常Validation完成

- 同一seed44 epoch3 checkpoint、不重训，采用`standalone_training_source_with_prefill_overlap_targets_v2`得到 **56.7503 Overall /89.5040 Yes-No /24.0906 Free-form**，where59.4132。相对旧mask结果55.6479，Overall **+1.1024**，配对独占正确202/133，按图像簇配对95%差值CI[+0.4775,+1.7333]；Free-form **+2.3612**，Yes/No-0.16。来源为用户提供JSON，本任务未独立拉取服务器产物。
- 当前正常V0基线更新为56.7503，旧值保留作实现历史。相对Static P20 seed44高1.8853、相对CoCoOp-style seed44低0.6550，尚无针对这两个基线的新配对统计。已确认推理接口曾造成实质性损失，尚未验证公共偏移退化、视觉定位机制或稳定性；不能据此直接加Norm或重训。输出：`pathvqa/outputs/visual_selection_offset/diagnostics/pathvqa_v0_seed44_mask_fixed_validation_20260923_1`；两项关闭干预仍无结果。
- 用户已授权恢复128条前向诊断及两项关闭干预，配对基线固定为上述修复后预测，统一v2协议，跳过正常基线重跑。代码准备完成，服务器结果仍待回传；不能提前判断公共偏移、条件净收益或是否值得补救训练。

### 2026-09-23 V0修复mask后两项推理关闭干预

- 同一seed44 epoch3、完整Validation、修复后正常基线56.7503：`offset_off`为49.2251（-7.5252，配对95%差值CI[-8.4364,-6.5907]），Free-form13.9438（-10.1468）、where37.8973（-21.5159）；`condition_off`为51.9412（-4.8091，CI[-5.5663,-4.0373]），Free-form17.3261（-6.7645）、where42.7873（-16.6259）。完整分项和独占正确数见账本。
- 当前checkpoint明显依赖偏移和视觉条件，但这不是重训消融，不能把分差当作可加的模块贡献，也不能证明问题引导定位正确。公共偏移即使存在也可能有用，关闭结果不排除其表达不足。暂不直接加Norm或重训，先读取已安排的小样本探针。结果来自用户消息，实际干预输出目录、提交号与探针统计尚未提供，本轮未运行实验。

### 2026-09-24 V1 seed44首次训练在3%停止

- `pathvqa_v1_visual_selection_prefix_p20_seed44`（PathVQA、model seed44/data seed42、提交`807cc9b`）在49/1845步、约4分49秒触发监控断言，未保存checkpoint，未评估Validation/Test，Overall等分数不存在。原因是把不同P20基底经BF16舍入后的“反算增量”强行要求几乎相同；实际共享偏移在算术上仍由同一个shift广播。只移除这个无效阈值、保留诊断值与有效检查；配置不变，需从头重跑。输出：`/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_seed44_20260924`。

## 2026-09-24 V1前置条件P20完成（梯度累积归一化偏差版本）

- `pathvqa_v1_visual_selection_prefix_p20_seed44`，PathVQA seed44/data seed42、3 epochs固定epoch3 Validation：**57.5491 Overall /89.4080 Yes-No /25.78 Free-form**，where62.8362，图像簇95%CI[56.03,58.96]；参数1,864,963。用户回传结果，未独立拉取服务器产物。
- 对修复V0 +0.7988，配对CI[-0.0652,1.6414]；对CoCoOp +0.1438，CI[-0.6944,0.9793]；对Static P20 +2.6841，CI[1.7788,3.5726]。静态基线收益明确；尚不能宣称优于V0或CoCoOp，也不能以CI跨0宣称等效。where相对V0/CoCoOp分别+3.4230/+5.1345，仅为分项点估计。参数约为CoCoOp的2.14倍，未建立参数效率优势。
- 本次保持已发现的归一化偏差跑完：TF5.0.0/Accelerate1.12.0，直接forward loss3.8914；累积16步缺少平均，日志及裁剪前梯度约放大16倍，非参数更新16倍。手工CE、全窗口/尾窗口梯度数值复核及旧基线实际版本审计仍待完成，不提前归因于架构或宣称稳定性。暂不启动修正重训、Test或其他seed。
- 输出：`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_seed44_20260924_1`，checkpoint `checkpoints/epoch_3`，预测/summary在`eval_validation/epoch_3`。TTFT0.083398s，TPOT0.035026s/token，28.55token/s；训练耗时/峰值显存待补，不将历史耗时差异当作受控性能比较。

## 2026-09-24 V1梯度累积归一化只读数值复核通过

- `pathvqa_v1_loss_scaling_audit`用原seed44 epoch3 checkpoint与PathVQA训练样本，不重训、不评估、不更新参数。加P20后的同一logits/labels手工因果CE与模型loss均为**1.68652809**（12有效token）；传入窗口`num_items_in_batch=228`后loss不变。
- 完整16步窗口裁剪前原Trainer梯度为手工等权microbatch参照的**15.9949倍**；尾部实际3步为**2.9981倍**。只设`model_accepts_loss_kwargs=False`分别为**1.0001/0.9999倍**，方向近乎一致，数值门槛全部通过。原V1 57.5491分保留“梯度累积归一化偏差版本”标记；不等于参数更新被放大16倍。
- 独立诊断目录：`pathvqa/outputs/visual_selection_prefix/diagnostics/pathvqa_v1_loss_scaling_audit_20260924`。历史V0、CoCoOp、Static P20、QDPT、LoRA的实际运行版本/损失路径表未包含在用户贴出的日志中，仍待读取JSON；不能推定旧成绩全部受影响。受审计结果保护的单独修正入口已经准备，但未启动，匹配seed44修正复跑须另行授权。
- 用户随后提供`audit_summary.md`：审计实际提交`e42ae4608bcbb93137b3c9e410a565f03800237e`、运行环境PyTorch2.8.0+cu128/Transformers5.0.0/Accelerate1.12.0；历史五项seed44产物均未提取到当时提交和库版本，因此损失归一化协议均为**证据不足**，不能追认全体受影响。表中“PEFT wrapper or source unavailable”对四种Prompt方法只是缺失源码证据的占位文字；只有LoRA训练入口明确使用PEFT。

## 2026-09-24 V1归一化修正复跑完成

- `pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed44`，PathVQA seed44/data seed42、3 epochs固定epoch3 Validation：**58.57 Overall /90.2080 Yes-No /27.03 Free-form**，where66.7482；图像簇95%CI[57.07,60.05]。Overall/Free-form为终端两位精度，完整summary待提取。配置参数1,864,963。
- 唯一计划训练改动为`model_accepts_loss_kwargs=False`。对原V1偏差版本Overall约+1.02、Yes/No+0.80、Free-form约+1.25、where+3.9120；对CoCoOp Overall约+1.16，对修复V0约+1.82。本次配对CI未提供，不能沿用旧V1的CI；旧基线归一化协议未知，不能据此宣称结构显著胜出或多seed稳定。旧57.5491保留偏差标记。
- 输出：`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed44_20260924`，预测和summary在`eval_validation/epoch_3`。TTFT0.084144s，TPOT0.035596s/token；最终训练耗时、显存、提交及诊断待补。下一步仅从已有产物提取精确分数、配对比较和训练记录，不自动增加训练或Test。

## 2026-09-25 V1修正版本只读诊断预检失败

- `pathvqa_v1_norm_fixed_seed44_diagnostic`在均匀地图小样本预检读取`p["grid"]`时因诊断元数据未写入而停止（`KeyError`）。可能已经完成正常预测核对、基线配对和128题探针，但用户未提供其数值；三项完整Validation干预均未完成，没有新分数。原V1修正版本约58.57分不变。失败输出位于`pathvqa/outputs/visual_selection_prefix/diagnostics/pathvqa_v1_norm_fixed_seed44_diagnostic_*`，具体后缀未从回传信息确认。现仅补齐探针网格记录，保留原预检门槛后重跑；不重训、不跑Test或其他seed。

## 2026-09-25 V1归一化修正版配对与机制诊断完成

- 正常分数精确为58.5717 Overall、90.2080 Yes/No、27.0262 Free-form、what21.9780、where66.7482。固定seed44 epoch3，6259题/832图。对原V1/修复V0/CoCoOp/Static配对差分别+1.0225/+1.8214/+1.1663/+3.7067；图像簇95%CI分别[0.2861,1.7806]/[0.9927,2.6473]/[0.4047,1.9510]/[2.7645,4.6560]，均排除0。仅适用于这些checkpoint，不证明多seed稳定或排除历史训练协议差异。
- 同类型条件问题错配55.6958（-2.8759，CI[-3.4472,-2.2992]），跨类型51.8933（-6.6784，CI[-7.4929,-5.8937]），均匀地图57.3574（-1.2143，CI[-1.7321,-0.7077]）；预测改变比例13.96%/23.15%/12.94%。支持当前checkpoint利用问题内容和非均匀视觉选择，但不是正确定位证明、重训消融或三层必要性证据。
- 128题探针同图换问题覆盖128/128、同问题换条件图像99/128；原始地图/摘要/偏移统计未随报告提供，不能判断三层冗余。干预分项及分歧图像人工核查同样待提取。输出`pathvqa/outputs/visual_selection_prefix/diagnostics/pathvqa_v1_norm_fixed_seed44_diagnostic_20260925_1`；本次用户回传report，未独立拉取JSON。不新增训练或Test。

## 2026-09-25 V1已完成诊断的原始产物补读（只读）

- 独立读取同一诊断目录的JSON及已导出的60张分歧图，无新增模型前向/评估。三项干预的分项正常→干预：同类型错配Yes/No 90.2080→88.9600、Free-form27.0262→22.5271、what21.9780→17.5039、where66.7482→60.1467；跨类型分别87.3920/16.4965/14.5604/32.2738；均匀地图分别89.1520/25.6541/21.1146/61.6137。同类型错配实际覆盖6259/6259，无保持原状题目。各项独占正确数、图像簇配对CI与题/图像数见`EXPERIMENT_RESULTS.md`；均匀地图的what子组CI跨0，子组分析均为探索性。
- 128题共同网格地图JS中位数：5↔11 0.303、5↔17 0.357、11↔17 0.221；对应投影前共同Value摘要余弦0.951/0.931/0.965，摘要相对L2 0.343/0.389/0.290。地图差异在摘要处有所压缩，却未缩成相同摘要。偏移/P20 RMS中位数0.376，去探针均值后的偏移范数中位数22.50（原始40.63），存在公共分量也存在差异。
- 同图换问题128/128，偏移原始/去均值相对变化中位数0.189/0.400；同问题换条件图像99/128，中位数0.489/0.794。在共同有效99题上，换问题中位数0.241/0.676。两种替换取样不同，不能把中位数差解释成图像因果贡献更大。图像错配缺29题：匹配必须使用此前存入、不同图且完全相同视觉网格的特征；其中5题可确认是库锚点，另外24题的具体原因因未保存网格/库状态而无法区分。无零范数。四组共60张预选分歧图以器官/系统辨认为主，另有明显答案粒度和措辞评分差异；复杂病理切片无法仅凭目视定论。
- 结论：当前checkpoint依赖真实问题内容与非均匀空间权重，应暂保留两条路径。三层11/17虽最相近，差异仍不小，缺少单层性能归因，不指定删层或宣称参数可安全减少。未证实定位正确、多seed稳定或历史基线协议等价；本次不执行简化训练。

## 2026-09-25 修正V1 seed45完成

- `pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed45`，PathVQA data seed42、固定epoch3 Validation：57.17 Overall、88.9920 Yes/No、25.43 Free-form、where63.5697，图像簇95%CI[55.67,58.58]。Overall/Free-form为两位终端精度，精确summary待补。输出`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed45_20260925`，预测/summary在`eval_validation/epoch_3`。
- 与seed44组成两seed均值约57.87、分差约1.40；旧QDPT对应均值59.0350、分差3.4830。参数减少约76.1%，均值也低约1.16，不能称不扣分稳定化；仅两seed尚不足以确认方差改善。两次均较同seed历史CoCoOp点估计更高（seed45约+0.77），但旧协议未知、seed45配对未做。
- seed45 TTFT0.049916s、TPOT0.016547s/token，比seed44快很多；先查GPU/运行时/注意力后端/生成与计时设置，不归因于seed。下一候选为原样seed46，但本次未启动或新增授权；无Test。

## 2026-09-25 修正V1 seed46及三seed汇总

- seed46固定epoch3 PathVQA Validation **57.58 Overall /90.1760 Yes-No /25.08 Free-form**，where64.5477，图像簇CI[56.15,58.99]；输出`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual_selection_prefix_p20_norm_fixed_seed46_20260925`，预测/summary在`eval_validation/epoch_3`。Overall/Free-form为终端两位精度，精确summary待补。
- seeds44/45/46约58.57/57.17/57.58，Overall **57.77 +/-0.72样本标准差**，极差1.40；Free-form约25.85 +/-1.04。旧QDPT59.15 +/-1.75：参数少76.1%、均值低约1.38、观察到的波动较小，不能称不扣分稳定化。CoCoOp历史56.31 +/-1.14：当前三seed点估计均更高，但历史协议未知。V1可作为下一轮固定参照；不自动加训练或Test。

## 2026-09-25 V2逐位置三层混合seed44：未见收益

- `pathvqa_v2_layer_mix_prefix_p20_norm_fixed_seed44`，PathVQA seed44/data seed42、固定epoch3 Validation：58.0764 Overall、90.3040 Yes-No、25.9413 Free-form、where64.0587，配置参数1,865,023。相对同seed修正V1分别-0.4953/+0.0960/-1.0849/-2.6895。Overall配对CI[-1.2189,0.2228]，Free-form[-2.2284,0.0608]；全部已提供分项CI均跨0，未证明等效或显著退化。
- 保留V1，不自动补seed或调alpha；本次没有证据支持用逐位置层混合替换共享偏移。不能泛化为更高自由度都无用。最终alpha/梯度与有效偏移诊断未提供，不推断系数是否学开。
- 输出`pathvqa/outputs/visual_layer_mix_prefix/pathvqa_v2_layer_mix_prefix_p20_norm_fixed_seed44_20260925`，预测/summary在`eval_validation/epoch_3`。TTFT0.050350s、TPOT0.016425s/token；无Test/其他seed。

## 2026-09-25 V2 alpha只读审计

- 已完成V2 seed44 epoch3 checkpoint及93条既有日志读取，无前向或新评分。alpha相对1的RMS变化0.0136534、最大0.03317368；三列位置std约0.00913/0.00499/0.01084，W加权位置映射差异R=0.0094413683（约0.944%）。alpha有梯度且在变化，但只形成弱的位置差异；40.352%是微小变化中的位置分量占比，不是输出贡献。
- 未保存c/b_l/逐位置偏移，不能恢复样本级差异。不能从此证明强分工无用，也不能断言加大学习率会涨分；仅本次配置未充分形成强分工且没有性能收益。保留V1，不追加训练。输出位于V2运行目录`diagnostics/alpha_readonly_20260925_213130`；原V2 58.0764分不变。

## 2026-09-26 V3后置条件P20 seed44：未见改善

- 固定epoch3 PathVQA Validation58.2361 Overall、90.5920 Yes-No、25.9732 Free-form、where64.7922；对V1分别-0.3355/+0.3840/-1.0530/-1.9560。Overall配对CI[-1.0751,0.3930]，Free-form[-2.1592,0.0313]；所有已给区间跨0，不能称等效或不丢分。参数1,864,963，训练6477.7823s，峰值25010671104bytes，提交e4662ca2fb0872bee13d2babd7de1346c4fd1799，精确输出路径待补。
- 保留V1，暂不补V3 seed/扫位置。前置Prompt的读取限制未被证实为性能瓶颈；问题错配仍证明既有模型依赖条件，但不能证明重训后该条件必要，也不能直接指导改哪里。下一步不凭解释缺口继续堆接口改动。

## 2026-09-26 V1 seed44拟合检查：开放回答在Train也欠拟合

- 固定seed42分层抽样Train/Validation各256题，非官方Overall。抽样总准确率61.7188/53.1250，Yes/No96.8750/87.5000，what25.0000/20.8333，where75.0000/64.5833，other31.2500/6.2500。what训练集仅25%，说明开放识别并非只在Validation泛化失败。答案正文题目等权CE为Train/Validation0.9572/1.2061，模板CE约0.05，错误主要不在结束符。
- 频次影响强：Train中出现1/2-5/6-20/21+次的答案，抽样Train准确率仅2.70/8.33/33.33/84.18%，Validation为0/0/15.38/74.86%。有实质内容错误，也有`due to trauma`之类语义接近但精确匹配失分；措辞问题不足以解释Train what的低分。两split无重叠图像，但37组规范化问答文本重复。
- 训练日志epoch平均loss 0.8822→0.7100→0.6490，末20%均0.6389，未反弹；但缺少早期Validation checkpoint，不能仅据loss保证延长会涨分。唯一优先建议：保持结构与监督不变，做一次从头5 epochs的归一化V1 seed44受控实验，并用完整Validation+同一拟合探针判断。尚未授权，未启动。输出`pathvqa/outputs/visual_selection_prefix/diagnostics/pathvqa_v1_norm_fixed_seed44_fit_audit_20260926`。

## 2026-09-26 V1五轮seed44：59.3386

- `pathvqa_v1_norm_fixed_5ep_seed44`固定epoch5 Validation59.3386 Overall、90.8800 Yes/No、27.8877 Free-form、what22.0565、where72.3716；参数仍1,864,963。对三轮+0.7669（配对CI[0,1.5370]），Yes/No+0.6720、Free-form+0.8615、what仅+0.0785、where+5.6235（探索性CI[1.4706,9.7561]）。净增48题，其中where23题，不能称what或长尾已解决。主结果不是挑最高checkpoint。
- 拟合探针Train正文CE0.957240->0.794073，Validation1.206112->1.137455；分层准确率61.7188->62.5、53.125->56.6406，不是官方Overall。新输出manifest因记录来源元数据而文件SHA变化，但比较器已逐项核对两侧各256题的question ID、问题、答案、图像ID和分层，确认样本内容一致。
- 输出`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_norm_fixed_5ep_seed44_20260926_2`，主checkpoint `checkpoints/epoch_5`，完整预测/summary在`eval_validation/epoch_5`，拟合审计`fit_audit_epoch_5`。下一候选为原样5ep seed45，不自动启动；GPU操作一律由用户亲自执行。

## 2026-09-26 五轮V1 seed45成绩节选

- 按当前授权实验上下文归属`pathvqa_v1_norm_fixed_5ep_seed45`，用户JSON为58.5077 Overall、90.4320 Yes/No、26.6752 Free-form；节选未含seed/输出路径，完整summary身份和配对统计待补。较三轮seed45约+1.34/+1.44/+1.25。
- 若上述身份确认，五轮seed44/45均值58.9232、分差0.8309，两seed均提高；建议下一候选原样五轮seed46，尚未授权启动。无额外参数，增加训练成本，不宣称两seed已证明稳定性。

## 2026-09-27 五轮V1 seed46及三seed汇总

- 按已授权seed46计划归属，回传58.7314 Overall、90.3360 Yes/No、27.2176 Free-form、where68.7042，图像簇CI[57.2346,60.0702]；精确输出路径/运行身份/配对及拟合结果待完整报告。
- 五轮44/45/46为59.3386/58.5077/58.7314，Overall **58.8592 +/-0.4299样本标准差**，range0.8309；Free-form27.2602 +/-0.6074。三个seed均比三轮提高。参数仍1,864,963，不是1M；压到1M保分尚未验证。
- 对历史旧Sandwich均值低0.2930、参数少76.1%、观察波动较小，但训练预算和历史协议有差异；旧all-after为58.9658 +/-0.4799也应列出。三seed不证明统计等效或普遍稳定。本轮未启动新训练/Test。

## 2026-09-27 Visual20首次启动失败（无训练）

- `pathvqa_v1_visual20_lr1e4_norm_fixed_5ep_seed44`在模型构造审计阶段因子类删除`visual_s8/visual_av10`后仍调用父类参数分组而报`AttributeError`；尚未进入真实batch预检、训练或评估，无分数。已改为子类直接返回Visual20参数组；实验定义不变，须由用户重新执行。

### 2026-09-27：统一 Visual20 五轮 seed44 明确退步
- `pathvqa_v1_visual20_lr1e4_norm_fixed_5ep_seed44`，PathVQA固定epoch5：Overall57.7249 / Yes-No90.5920 / Free-form24.9521；what20.4867、where59.6577。相对原五轮seed44：Overall-1.6137，图像簇配对95%CI[-2.4277,-0.8014]；Free-form-2.9355，CI[-4.2262,-1.6702]；where-12.7139。101道净损失中92道是开放回答。输出`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual20_lr1e4_norm_fixed_5ep_seed44_20260927_1`。
- 结论只适用于“18->20且前8行LR3e-5->1e-4”的联合修改，不能归因于20这个数量，也未证明原分组有语义分工。保留原五轮V1；建议先用18个统一1e-4拆分变量，再决定是否继续深层/叠加。候选尚未执行；所有GPU工作由用户完成。

### 2026-09-27：深层逐层5未改善，原Visual18继续保留
- `pathvqa_v1_deep_visual5_l16_23_norm_fixed_5ep_seed44`，固定epoch5 PathVQA：58.2042 Overall /89.5680 Yes-No /26.9304 Free-form；what21.1538、where70.4156。对原五轮seed44 Overall-1.1344，配对95%CI[-1.9743,-0.2986]；Yes-No-1.3120，CI[-2.2705,-0.3537]；Free-form-0.9572，CI[-2.3604,0.3932]。输出`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_deep_visual5_l16_23_norm_fixed_5ep_seed44_20260927`。
- 预期Yes-No收益未出现，不自动叠加；两次布局替换失败支持保留原8+10配置，但不能证明18的特殊性或分组机制。原版与两替代方案的学习率/布局仍有混杂，且单checkpoint配对区间不涵盖训练seed方差。原五轮V1仍为主候选；无新增GPU运行。

### 2026-09-27：原18统一低LR消融失败，损失集中在Yes/No
- `pathvqa_v1_visual18_uniform_lr3e5_norm_fixed_5ep_seed44`，PathVQA固定epoch5，唯一预定改动Av10 LR1e-4->3e-5。Overall57.9805 /Yes-No88.5760 /Free-form27.4729；what22.0565、where68.2152。对原五轮V1 Overall-1.3580，配对CI[-2.1509,-0.5695]；Yes-No-2.3040，CI[-3.2434,-1.3479]；Free-form-0.4148，CI跨零。净少85题，其中72道Yes/No；what净分相同但双方各143独占正确，行为并未相同。输出`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_visual18_uniform_lr3e5_norm_fixed_5ep_seed44_20260927`。
- 保留原两档LR有直接同布局对照依据，但只适用于当前seed、五轮和3e-5对照；不能证明分组语义职责、所有统一LR都差或18数量特殊。统一高LR旧对照使用20个，仍有数量混杂。现有结果不保证深层10+10有效，不自动启动新实验。

### 2026-09-28：最后一次深层10+10失败，探索结束
- `pathvqa_v1_deep_visual20_split_lr_l16_23_norm_fixed_5ep_seed44`，PathVQA固定epoch5：Overall57.2935 /Yes-No89.4720 /Free-form25.2074，what20.7221、where60.8802。对原五轮V1 Overall-2.0451，配对95%CI[-2.8918,-1.2314]；对Deep5 Overall-0.9107，CI[-1.6792,-0.1459]，Free-form-1.7230，CI[-2.9941,-0.4504]。输出`pathvqa/outputs/visual_selection_prefix/pathvqa_v1_deep_visual20_split_lr_l16_23_norm_fixed_5ep_seed44_20260928`，完整原始结果及双对照记在主账本。
- 深层双LR配置未能挽救性能，不支持将原两档LR机械扩展到八层。保留原五轮V1（1,864,963参数，已有三seed58.8592±0.4299）；8+10只是已测配置中的经验选择，未证明数量特殊或两组语义分工。按用户约定探索到此结束，不追加实验/seed/Test/压缩。账本留本地，不单独提交推送。

### 2026-09-28：新版V1 SLAKE三seed完成（运行路径待补）
- 按当前冻结五轮V1全语言Test计划关联，seed44/45/46为75.55/76.31/78.37，Overall76.7433±1.4591，range2.82；CLOSED83.6967±1.7956、OPEN72.1267±1.3102、KVQA57.4267±2.5506、VQA79.5667±1.2994、EN77.6967±0.3790、ZH75.7667±2.5950。精确实验输出路径、样本数、执行commit与时间待补，不虚构。
- 对历史最终Sandwich旧QDPT76.95±0.44，均值约-0.21，参数7.805M->1.865M下降76.11%，但观测seed波动更大，不能声称跨数据集稳定性改善或已证明性能等价。ZH/KVQA波动大且子集可能重叠，不作独立原因归因。保留全部三seed，不因Test结果重开调参；已有跨数据集/基线/消融补证据计划继续。

### 2026-09-29：RSVQA-LR未训练基座Test基线
- `rsvqa_lr_base_qwen3vl_test`完整10,004题/100图：OA57.5770、AA58.8947；rural/urban69.0000、presence63.0457、count29.8948、comparison73.6382，图像簇95%CI[56.3944,58.7048]。输出`RSVQA/outputs/rsvqa_lr_base_qwen3vl_test_20260929`。
- OA按全部题加权，AA是四题型准确率的等权宏平均；类型分布不均且Count最低，因此二者不同。该结果是不训练、不加载checkpoint的固定跨域参照，不提供seed稳定性证据。

### 2026-09-29：RSVQA-LR V1完成，方案A为负消融
- RSVQA `rsvqa_v1_norm_fixed_5ep_b4a8_seed44`：固定epoch5 Test OA85.0360/AA86.0812，四类92.0000/91.0998/69.1211/92.1039，100图簇CI[83.8016,86.2155]；对基座OA+27.4590、AA+27.1865。输出`RSVQA/outputs/visual_selection_prefix/rsvqa_v1_norm_fixed_5ep_b4a8_seed44_20260929`。这是适配收益，静态/CoCoOp与LoRA同协议比较尚无结果；Count按区间评分。
- A `pathvqa_v1_direct_summary_norm_fixed_5ep_seed44`：固定epoch5 Validation55.9035/89.1200/22.7824，对原五轮Overall-3.4351，CI[-4.2897,-2.5828]；Free-form-5.1053，CI[-6.5820,-3.6907]。约0.879M参数直接摘要偏移不能保住原分数，支持原读写映射相对该替代方案的价值，不证明所有投影参数不可压缩。alpha校准/训练日志待补。输出`pathvqa/outputs/visual_selection_prefix_direct/pathvqa_v1_direct_summary_norm_fixed_5ep_seed44_20260929`。B结果未回传，不据A推断B。

### 2026-09-29：消融命名与V1B实现状态
- 上述879,364参数的去瓶颈共享偏移方案正式简称 **V1A**。V1B已实现但尚无运行结果：完整保留原V1条件头与1,864,963参数，只把生成向量作为第21个独立前缀token，序列为`[P20;b;原chat]`，不再给P20加偏移。A/B同时存在映射与注入接口差异，后续分数差不能解释为单因素效果。

### 2026-09-30：V1B与RSVQA LoRA结果
- V1B `pathvqa_v1b_evidence_token_norm_fixed_5ep_seed44`，固定epoch5 Validation：57.4533/90.0160/24.9840，Overall较原V1低1.8853，Free-form低2.9037；保留完整映射但改20+1独立token没有保住分数，暂保留原共享偏移。单seed、配对CI未回传，不泛化为所有插入方式无效。输出`pathvqa/outputs/visual_selection_prefix_evidence/pathvqa_v1b_evidence_token_norm_fixed_5ep_seed44_20260929`。
- RSVQA LoRA `rsvqa_lr_lora_full_model_attention_r8_b4a8_seed44` Test OA87.0552/AA87.7162；四类92/91.6074/74.2789/92.9785。比V1 OA高2.0192，最大题型差在count（5.1578）。本地配置LoRA7,077,888参数、3epochs；V1 1,864,963参数、5epochs，参数少73.6509%，但不可表述同训练预算或精度持平。配对CI待补。输出`RSVQA/outputs/lora/rsvqa_lr_lora_full_model_attention_r8_b4a8_seed44_20260929`。

### 2026-09-30：三项PathVQA消融完成
- 同seed44/归一化五轮/固定epoch5 Validation：C-static 56.7343，较V1 -2.6042 CI[-3.4869,-1.7527]；C-qmap 58.7314，-0.6071 CI[-1.4307,0.1939]；C-noVisual 57.9805，-1.3580 CI[-2.1390,-0.5650]。三者输出均位于`pathvqa/outputs/visual_selection_prefix/ablations/pathvqa_v1_{c_static,c_qmap,c_no_visual}_norm_fixed_5ep_seed44_20260930`。
- 动态整体与Visual18有当前seed上的总体收益；问题引导地图的总体收益未确定，where下降10.0244且该子组CI低于零。qmap仍有图像条件地图和问题条件层门控，不能写成无问题条件。where不等同空间定位正确；不宣称跨seed机制稳定。
- Visual18仅18432参数，移除后Free-form低2.5526，80/85净损失来自开放回答，支持保留。uniform继续暂缓；完整分项、配对、成本及路径已记主账本。

### 2026-10-01：LoRA-r2近似等参数对照完成
- `pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44`固定epoch5 Validation：57.1018/88.8000/25.4946；Overall图像簇CI[55.5761,58.5195]。完整V1同seed五轮高2.2368 Overall、2.3931 Free-form。配置参数1,769,472 vsV1 1,864,963，为近似等参数；两者有效batch32，但microbatch1/32与2/16不同，不能隐去。单seed不证明普遍优势。输出`pathvqa/outputs/lora/pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1`；`paired_vs_v1_5ep.json`仅回传路径，内容未读，显著性待补。原batch2 OOM保留独立失败记录。

### 2026-10-01：LoRA-r2配对统计补齐
- 原报告方向LoRA−V1；转为V1收益：Overall+2.2368，图像簇95%CI[1.2824,3.2133]，V1独占462/LoRA独占322，净多140题。Yes/No+2.0800 CI[1.0069,3.1573]；Free-form+2.3931 CI[0.8327,3.9988]。10000次/seed42，6259题832图。该固定checkpoint比较支持V1总体优势；分项探索性，不能外推多seed或消除b1a32/b2a16协议差异。完整报告已追加主账本，覆盖此前配对待回传状态。

### 2026-10-01：五任务最终Test完成
- Suite `outputs/five_task_test_suite/suite_20261001_134036_879815`：PathVQA原V1五轮44/45/46现有checkpoint Test为59.8006/59.1904/58.3718，均值59.1209±样本SD0.7169；Yes/No90.8685±0.4402，Free-form27.3260±1.0709。与此前Validation均值分开，不选最高seed。
- RSVQA五轮b4a8 seed44静态Visual18+P20 OA84.4362/AA85.7665；原CoCoOp-style无Visual18 OA86.1455/AA86.9998。输出为suite目录下同名任务目录，精确路径/commit/参数/训练成本见主账本原报告。
- CoCoOp−V1 OA+1.1096 CI[0.2599,1.9890]，更少参数且该seed总体更好；V1−静态OA+0.5998 CI[-0.3899,1.5195]，总体收益未确定。V1−LoRA OA-2.0192 CI[-2.9982,-1.0596]，AA-1.6350 CI[-2.9728,-0.3457]。不能宣称普遍优于简单动态提示或各领域最佳参数效率；RSVQA不据Test重调。Count子组差异不作为空间定位证明。


### 2026-10-08：新版V1电气结果与LoRA协议补齐
- V1电气675/954=70.7547169811%（70.75），用户确认完全迁移PathVQA配置、无领域调参。方法1,864,963参数/五轮配置；实际运行身份、seed、路径、训练报告与配对统计待补，不能沿用旧seed47当作已证实。电气LoRA-r8协议明确为3轮、seed44，677/954=70.96，分数不变。
- 电气正确数：静态663、CoCoOp671、V1 675、LoRA677、旧QDPT681。V1较LoRA仅少2题、较旧QDPT少6题，参数分别少73.65%/76.11%；支持描述参数与分数取舍，不证明等效或显著性。完整汇总表已更新，旧更正记录保留。


### 2026-10-08：电气seed明确更正、论文范围收缩
- 用户核对LoRA-r8训练CFG后更正：电气LoRA-r8为3轮、seed47（此前44错误）；V1同为seed47。分数均不变：LoRA677/954=70.96，V1 675/954=70.75。精确运行名/路径等仍待补。
- 论文用汇总已移除全部旧QDPT结果、比较与开发历史附录；旧记录保留在主账本供追溯，不进入论文。正文比较围绕最终V1、基座、静态、CoCoOp和LoRA。
## 2026-10-08 SLAKE原CoCoOp seed44代码准备（未运行）

原P20/H160、873120参数，无Visual18/问题条件；从头3轮、归一化False、完整中英epoch3 Test。已SSH只读核验PathVQA历史报告/配置/日志的结构、学习率和epoch，但历史库版本/batch覆盖值/归一化仍未知，不宣称完整协议相同。SLAKE V1基线精确绑定`slake_v1_norm_fixed_5ep_seed44_20260928`，2094题75.55；新CoCoOp三轮对V1五轮须披露。独立入口`bash slake/run_cocoop_style_seed44.sh`，启动先只读身份/完整性核验；全量Test后图像簇配对10000次seed42，分项探索性。未启动GPU、无新结果、默认不关机；用户回传成功或失败产物后补齐两账本，不改变历史成绩。
- **2026-10-08 SLAKE CoCoOp运行更正：** 三轮训练成功，epoch1/2/3及final齐全；Test未开始。启动器误将9835条原始清单与9834条有效训练数据等同，空答案qid1622被原SLAKE loader排除，导致训练后核验失败。精确目录`slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_125232_604532`，924步、4407.9755秒、873120参数。不是训练失败，不应重训；当前无Test成绩。只读定位，未修改代码或启动GPU；账本留待相关代码提交。
- **2026-10-08 SLAKE CoCoOp运行更正：** 三轮训练成功，epoch1/2/3及final齐全；Test未开始。启动器误将9835条原始清单与9834条有效训练数据等同，空答案qid1622被原SLAKE loader排除，导致训练后核验失败。精确目录`slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_125232_604532`，924步、4407.9755秒、873120参数。不是训练失败，不应重训；当前无Test成绩。只读定位，未修改代码或启动GPU；账本留待相关代码提交。


### 2026-10-08：SLAKE CoCoOp seed44 Test77.03
- 原CoCoOp-style三轮seed44回传Overall77.03；较同seed五轮V1 75.55高1.48，873120参数不到V1一半。Test分项/CI及正式评估路径待补；已有训练目录见主账本。单seed不与V1三seed均值比较宣称稳定胜出。
- 同为图像条件共享P20偏移，V1增加问题条件选择与视觉适配，额外结构未在所有领域转化为收益；SLAKE/RSVQA优先承认强简单基线，PathVQA选择消融限定贡献边界。冻结V1，不据Test追加调参。


### 2026-10-08：SLAKE CoCoOp完整分项与正式评估路径补齐
- Test2094题1613对/481错，无缺失/额外预测。Overall77.03，CLOSED83.85/OPEN72.50，KVQA59.93/VQA79.53，EN78.04/ZH75.99。比同seed V1多31题；全部分项点估计高于V1，最大KVQA+4.50，不能简单解释为只修正Yes/No。配对CI仍未回传。
- 评估目录`slake/outputs/cocoop/slake_cocoop_style_p20_h160_norm_fixed_3ep_seed44_20261008_143843_694315`，实际epoch3 checkpoint来自已训`..._20261008_125232_604532`，没有重新训练。正式路径、完整成本/评分/时间字段见主账本。
- 时间计数47612比2094+3638正好多20*2094，疑似包含P20；不据聚合201.315tokens/s声称输出速度优势。保留回传字段以便审计，评分成绩不因此更改。
## 2026-10-08 SLAKE独立V10准备完成，未训练

保留V1问题编码、三层Q/K地图和层门控、P20及原Visual18；用beta加权地图读出单个原生2560维Value摘要，经2560→160→2560 Meta-Net生成共享P20偏移，无重复softmax/除3。移除旧Value LN/64维投影/分块输出头，CPU mock实际逐组核验1,685,923参数，28个共有张量同seed原V1初值一致，输出Normal(0,1e-4)/bias0、Meta-Net LR1e-4。五轮44/42/b2a16、归一化False、固定epoch5完整双语Test，主对照CoCoOp77.03（三轮/无Visual18），参考V1 75.55（五轮）；精确路径绑定并通过CPU核验，不按最新目录猜测。4项本地数值/协议+2项GPU不可见CPU mock检查通过，无真实训练/推理成绩。入口`bash slake/run_v10_weighted_map_metanet_seed44.sh`，失败即停、无关机或额外seed；用户执行所有GPU步骤，结果回传后更新账本。

### 2026-10-09：V10 PathVQA三seed五轮Validation负结果

- seeds44/45/46 Overall57.7089/55.8236/56.7343，均值56.7556±0.9428；Yes/No89.0773±1.0166，Free-form24.5267±1.1699。
- 相对同seed V1分别-1.6297/-2.6841/-1.9971pp，三项图像簇配对95%CI均低于零。V1均值58.8592±0.4299；V10平均下降2.1036pp，未改善这三个seed的分散程度。
- SLAKE单seed简化收益不能推广为普遍过度设计；先融合再Meta-Net同时改变层身份保留、LN和瓶颈，具体损失原因尚未分离。PathVQA继续保留V1，不追加实验。实际时间戳输出路径/训练元数据待回传，完整成绩与统计已记主账本。
- 自动关机失败：2026-10-09T07:13:52.899933，`[Errno 8] Exec format error: '/usr/bin/shutdown'`；不等于已关机。仅本地账本更新，不独立提交。

### 2026-10-08：V10 SLAKE seed44五轮Test完成

- slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44：固定epoch5完整双语Test2094题/180图，1632正确，Overall77.93696（77.94）；CLOSED84.69/OPEN73.45，KVQA58.80/VQA80.73，EN78.13/ZH77.73。原V1地图与Visual18保留，先按问题层权重融合地图、读取一份共同Value摘要，再用统一2560→160→ReLU→2560 Meta-Net生成P20共享偏移。
- 对同seed五轮V1：+2.3878pp，图像簇配对95%CI[+0.8889,+3.8911]，独占正确135/85，净增50；OPEN+2.6232，CI[+0.7394,+4.5342]；ZH+3.9690，CI[+1.5136,+6.6084]，净增41，EN净增9。分项探索性，不作机制归因。
- 对三轮CoCoOp：+0.9074pp，CI[-0.3792,+2.2212]，独占100/81，净增19；点估计领先，未确认显著优势。V10五轮且有Visual18，CoCoOp三轮且无Visual18/LR与初始化不同，不能把成绩差异全归地图。
- 已CPU核验实现参数1,685,923，比V1少179,040（9.6002%）；实际训练报告/版本/执行提交/成本及梯度、激活轨迹未回传。结果支持简化生成头，不证明64维块重叠或梯度被堵。没有新增seed/重训/其他GPU任务。
- 输出：/root/autodl-tmp/Qwen3-VL-modify-test/slake/outputs/v10/runs/slake_v10_weighted_map_metanet_h160_norm_fixed_5ep_seed44_20261008_174753_716357；epoch5 checkpoint及eval_test/epoch_5/slake_predictions.json、slake_summary.json。完整配对与原文已记主账本；本地记录不单独提交推送。
## 2026-10-10 最后一试：P20 LR0.1未获收益，结束探索

PathVQA修正版五轮seed44/data42，仅P20 LR0.3→0.1：Overall58.3160/Yes-No90.4320/Free-form26.2923，what21.1538/where66.7482。对修正版58.6835 Overall -0.3675pp，图像簇95%配对CI[-1.1936,0.4482]；对V1 59.3386 -1.0225pp，CI[-1.8899,-0.1622]。不支持降低P20 LR有收益，也不证明两配置等效或学习率总体无关。1691043参数，10737.3951秒，commit b081a5819bb89afc8639808a2f4cbac82fbd01de；服务器产物pathvqa/outputs/v10_head_fixed/pathvqa_v10_condition_head_ln_default_metanet_h160_lr3e4_p20lr01_norm_fixed_5ep_seed44_20261009_205616_564163。完整原文已保存cpu_curve_audit_20261009/v10_p20lr01_user_result.txt；保留V1论文主方案，最后一试结束，不自动追加实验。
## 2026-10-10 清理P20 LR0.1入口；准备SLAKE/RSVQA-LR

LR0.1既有58.3160及全部历史产物保留，仅清理专用代码。新增V10条件头修正版SLAKE→RSVQA-LR串行seed44/data42，从零五轮、固定epoch5官方Test，恢复P20 .3，batch2/累积16，其余沿PathVQA成功修正版，1691043参数。尚未运行，分数未知；Bash入口退出时先保存日志/状态，再立即/usr/bin/shutdown，成功失败均执行。GPU用户启动，失败停止后续，不重试。
## 2026-10-10 V10修正版跨数据集补充

SLAKE五轮seed44：77.32，CLOSED83.61/OPEN73.13，KVQA62.17/VQA79.53，EN78.04/ZH76.57；低于原V10 77.94，高于同seed V1 75.55和三轮CoCoOp77.03（仅点估计，无配对CI）。RSVQA-LR五轮seed44：OA85.4558/AA85.7081，四题型89.0/91.6751/70.0034/92.1539；比V1 OA+0.4198但AA-0.3731，仍低于CoCoOp86.1455和LoRA87.0552。用户输出为各数据集outputs/v10_head_fixed下20261010_002751_59639目录；完整身份/指标见主账本，运行报告/成本/CI待补。跨版本效果依赖任务，修正版不是普遍提升，不触发新调参。表格EXPERIMENT_COMPARISON_20261010.md。
## 2026-10-10 LoRA-r2 PathVQA seed44五轮正式Test完成

复用 `pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1` epoch5，无重训。Test6719题/858图：Overall57.42、Yes/No89.50（题型精度89.5003）、Free-form25.29；how12.9496/other44.4444/what19.263/when0/where68.2135/why4.5455。独立图像簇95%CI[56.13,58.72]。评估目录 `test_epoch5_20261010_095918_1103`，完整服务器根/时间数据见主账本。相对V1同seed Test59.8006约低2.38pp，但Test配对CI未提供；不复用Validation CI或推断多seed优势。1769472参数、b1a32、五轮训练背景保持。已更新汇总与计划，不追加GPU任务。
## 2026-10-10 新结果：电气基座与LoRA-r2

电气未训练基座534正确、用户显示55.974（534/954=55.97484%，路径待补）。SLAKE LoRA-r2五轮seed44完整Test2094题Overall80.80，CLOSED86.36/OPEN77.11、KVQA68.54/VQA82.59、EN81.43/ZH80.15；比同seed V1 75.55高5.25pp，无配对CI。输出slake/outputs/lora/slake_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261010_101607_1852。电气r2已由用户截图更正抄录：954有效、665正确/289错误、18跳过、正则失败0，69.71%（665/954=69.7065%），耗时1714.7秒/平均1.8秒。先前错误数值按用户要求移除，无评分口径冲突；seed/轮数/路径待补。比V1少10题约1.05pp，无配对CI。RSVQA-r2本次未回传。
## 2026-10-10 SLAKE未训练基座完整中英Test

按用户要求替换此前英文单独记录：完整中英Test2094题，Overall45.46、CLOSED56.10/OPEN38.39、KVQA34.83/VQA47.02、EN53.91/ZH36.79。TTFT mean .064479秒，TPOT .022408秒/token（44.627token/s），request mean .132864秒。SLAKE基座评估待办完成；精确运行名/输出路径/版本/CI待补，不自动追加GPU评估。
## 2026-10-10 正式Test分项补齐/RSVQA纯P20核查

PathVQA四份Test6719题已SSH只读确认，分项顺序Yes-No/FF/how/what/when/where/why/other：Base67.3409/2.1448/2.1583/1.3499/0/7.4246/0/0；P20 90.3331/21.2690/7.9137/16.4903/0/57.3086/0/22.2222；CoCoOp90.0952/25.3500/10.7914/21.2331/0/57.5406/4.5455/27.7778；r8 91.6121/27.7033/10.7914/21.7074/0/72.1578/4.5455/44.4444。精确路径见完整账本。当前服务器项目内未找到RSVQA seed44纯P20/51200参数完成产物；84.4362/85.7665为已核实69632参数Visual18+P20，禁止替代。没有新推理或训练。
## 2026-10-12 RSVQA-LR LoRA-r2五轮seed44完成

`rsvqa_lr_lora_full_model_attention_r2_norm_fixed_5ep_b4a8_seed44_20261010_150020_9726`：OA86.9252/AA87.378，四题型91.0/91.3706/74.3129/92.8286，CI=None。比V1 OA+1.8892、count+5.1918pp；比LoRA-r8 OA低0.1300pp，不认定等效或显著性。近等参数/五轮/b4a8配置下V1仍落后，参数预算不足不是跨领域差距的充分解释。完整报告/成本/配对待补；本任务已完成，不追加调参。
## 2026-10-12 RSVQA纯P20基线准备

旧84.4362 OA/85.7665 AA为Visual18+P20（69632参数），保留原记录。新准备rsvqa_lr_static_p20_norm_fixed_5ep_b4a8_seed44：只训练LLM前置20个Prompt（51200参数），ViT完全冻结且无Prompt，无条件生成器；44/42、五轮、b4a8、LR.3、累积修正False，固定epoch5官方Test。独立产物、尚未运行，结果未知；GPU用户执行，不关机、不重试。
## 2026-10-13 LoRA配置审计与SLAKE错误审阅完成

5套实际LoRA产物（PathVQA r2/r8、SLAKE r2、RSVQA r2/r8）由report+adapter+safetensors头核实192目标（视觉48、语言144）；r2 1769472、r8 7077888，alpha/r2、dropout.05、LR1e-4。r2五轮、r8三轮；PathVQA/SLAKE r2 b1a32而V1 b2a16，RSVQA同b4a8，不称完全公平。旧r8优化器由标准库pickle字节码补齐，PathVQA旧归一化未知；电气r2seed/轮数/路径、论文电气r8及SLAKE-r8实际产物暂缺，用户允许跳过，现存旧电气69.92/语言-only候选不能代填。

SLAKE2094题V1/r2官方成绩75.55/80.80，r2独占171/V1独占61/共错341，KVQA净+35、VQA净+75。固定40/20分层抽样seed42逐图审60题，多标签视觉39/知识16/表达27/标注疑义27，49不确定，不当总体比例。样本显示中英/肯定词形及答案粒度造成双向失分，不能把5.25pp全解释为知识或定位能力；涉及医学/标注的个案不作临床裁定。完整表、配置选择说明、来源索引、60例与6案例在pathvqa/outputs/cpu_lora_slake_audit_20261013/cpu_lora_slake_audit_20261013_v2/，同步服务器outputs同名v2目录。纯CPU、无模型/进程/GPU状态操作，无新实验或仅账本提交。
## 2026-10-13 V1 Image-only selection完成

PathVQA44/42、五轮固定epoch5 Validation：Overall57.7728/Yes-No89.6000/FF26.0370/what21.3501/where63.0807。对完整V1 Overall-1.5657pp，图像簇配对95%CI[-2.4046,-0.7351]；对仍含问题层门控的C-qmap -0.9586，CI[-1.8153,-0.1258]，均10000/42。相对V1 where-9.2910（探索性CI[-13.2353,-5.3790]）；相对C-qmap where+0.7335、CI跨零，新增总体损失主要为Yes-No净39题/总60题。支持完整问题条件分支在该固定seed下有净收益，但不证明定位正确/稳定性/跨领域普适；编码器删除同时减少参数容量，不作纯信息单因素因果归因。输出ablations/pathvqa_v1_image_only_selection_norm_fixed_5ep_seed44_20261013_110855_1161，完整路径/全部CI/分项见账本。初始化预检和成本元数据待回传；实验完成，停止，无新训练。
## 2026-10-14 V20更深三层负结果

PathVQA44/42五轮epoch5 Validation：V20读取7/15/23，Visual18仍17，Overall57.8846/Yes-No90.8160/FF25.0479/what20.8399/where59.4132。对V1 Overall-1.4539pp，配对95%CI[-2.2767,-0.6460]；FF-2.8398[-4.1839,-1.5069]；where探索性-12.9584[-17.2760,-8.5784]。净少91题，其中FF89、where53；Yes-No仅净少2且CI跨零。支持当前三处整体后移不如原布局，不能归因单层或泛化为深层普遍无用，也未检验第四层。产物v20/pathvqa_v20_deeper_three_l7_15_23_norm_fixed_5ep_seed44_20261013_170205_10331，完整数值见账本。保留V1主版本，V20只作探索，停止不追加；审计/成本元数据待现有报告补证。

## 2026-10-14 V20更深三层负结果

PathVQA44/42五轮epoch5 Validation：V20读取7/15/23，Visual18仍17，Overall57.8846/Yes-No90.8160/FF25.0479/what20.8399/where59.4132。对V1 Overall-1.4539pp，配对95%CI[-2.2767,-0.6460]；FF-2.8398[-4.1839,-1.5069]；where探索性-12.9584[-17.2760,-8.5784]。净少91题，其中FF89、where53；Yes-No仅净少2且CI跨零。支持当前三处整体后移不如原布局，不能归因单层或泛化为深层普遍无用，也未检验第四层。产物v20/pathvqa_v20_deeper_three_l7_15_23_norm_fixed_5ep_seed44_20261013_170205_10331，完整数值见账本。保留V1主版本，V20只作探索，停止不追加；审计/成本元数据待现有报告补证。


## 2026-10-14 原V1读写投影LR3e-4：尚未运行

仅value_blocks与prefix_output基础LR提高三倍；LN、问题门控及地图保持1e-4，原五轮V1 PathVQA44/42、固定epoch5 Validation，1864963参数。不是V10/V20，未有成绩；相对原V1 59.3386配对，全部GPU由用户启动，无Test/其他seed/自动关机。

## 2026-10-14 V1读写LR3e-4探索进展

PathVQA五轮seed44 Validation用户回报约58.88，对原59.3386约-0.46pp；精确分项/配对CI/路径待补，不与59.8006 Test混比。SLAKE同配置seed44五轮固定epoch5全语言Test入口已准备，尚未运行，对原75.55配对；只检验数据集依赖性，不自动根据Test继续调参。

## 2026-10-14 SLAKE V1读写头LR3e-4：77.79，配对改善

slake_v1_read_write_lr3e4_norm_fixed_5ep_seed44，44/42从零五轮固定epoch5全语言Test，1629/2094=77.793696；CLOSED84.33/OPEN73.45/KVQA63.67/VQA79.86/EN78.89/ZH76.67。对原V1 75.549188提高2.244508pp，图像簇配对95%CI[0.740398,3.790787]，10000/seed42；134题本次独占、87题原版独占，净增47。OPEN +2.6232、KVQA +8.2397、ZH +2.9042的探索性CI低端为正，其他子组CI跨零；KVQA贡献22/47净增，OPEN33/47，分类轴交叠。仅提高value_blocks与prefix_output LR，不改变地图Q/K；体现当前优化配置的SLAKE收益，机制/稳定性待证。PathVQA约58.88的结果仍保留，领域依赖线索尚需更完整证据；本次为Test上的探索实验，停止追加。输出slake/outputs/visual_selection_prefix/slake_v1_read_write_lr3e4_norm_fixed_5ep_seed44_20261014_131109_40238，实际训练报告及commit/成本待补。

## 2026-10-14 正式V1 PathVQA Test案例已完成

3图9题、27张真实5/11/17选择地图与层权重；额外1题独立重复确认map/权重差0。心脏和烧伤问题变化伴随层权重及不同程度地图变化，睾丸地图变化小；措辞匹配/知识关联/回答错误均保留。案例预选后才看map，V1五轮对CoCoOp/r8三轮，不能以定向案例估计总体收益或定位有效性。产物pathvqa/outputs/paper_cases_20261014/：3组PNG/PDF、原始JSON/原图/预测对照、共同色阶、JS/TV、英文图注与边界说明。使用原Test59.8006 checkpoint，GPU前向10次、训练0次，一次性授权结束并恢复用户GPU规则。


## 2026-10-15 补录纯P20与LoRA-r2范围更新

RSVQA-LR纯静态P20五轮seed44完成，OA84.5162、AA85.4137，城乡91.0／存在91.912／计数66.8137／比较91.929，CI=None；产物RSVQA/outputs/prompt_tuning/rsvqa_lr_static_p20_norm_fixed_5ep_b4a8_seed44_20261012_232449_1085，成功退出并于10月13日自动关机。本条纠正此前未回传状态；旧Visual18＋P20独立历史记录保留。主表和附录换入纯P20，V1较其OA高0.5198pp。用户取消PathVQA LoRA-r2 seed45／46；seed44 Test57.42已完成，Test配对统计仍为可选CPU补充。

## 2026-10-15 PathVQA r2 seed44 Test配对已补齐

V1 59.80056556对r2 57.41925882，6719题/858图像簇，V1−r2 +2.38130674pp，图像簇10000/seed42配对95%CI[1.498995,3.274050]，482/322双方独占、净增160题。YN +1.8739[.8341,2.9167]、FF +2.8895[1.4863,4.3062]、what +3.7578[2.1954,5.3101]；where −.2320[−4.1667,3.7123]，分项探索性。两次五轮seed44、有效batch32，V1 b2a16/r2 b1a32、近似等参数预算差异保留。r2 Test实际在原训练目录test_epoch5_20261010_095918_1103；57.42主表与Validation均保留。本机纯CPU产物pathvqa/outputs/test_paired_v1_r2_20261015/，原始预测身份/评分核验通过，无模型/GPU操作；统计完成，账本留待相关代码提交。

## 2026-10-15 三checkpoint分支使用CPU审计完成

同一Validation原始前1000题/122图：原V1中层11平均gate .5304、最大gate占52.9%、平均输出分量范数占比52.89%；低gate<.01覆盖26.9%，集中where（78/79题），低gate组分量占比中位.242%/P90 .690%。what组中层平均占比64.51%，where第5层平均占比88.00%，显示问句相关分工。LR版中层平均gate.5762、<.01为0、平均占比55.62%；V20中层15平均gate.7659、最大gate82.1%、平均占比73.86%。原9例观察范围由此扩充，三层继续保留，门控及范数占比作表征解释。输出分解最大绝对误差<=2.3842e-6；uniform控制/同图4174问句对/题型与对错分组及四图完整输出。官方完整Validation59.3386/58.8752/57.8846保持；fixed-order子集正确600/595/573仅描述子集。服务器outputs/v1_three_branch_audit_20261015/，本机同名pathvqa/outputs文件夹已含全部CPU报告/逐题统计/图表；552MiB原始NPZ包后台同步中，raw_sync_status.json记录下载/校验/解压状态。助手全程CPU后处理；账本留本地待相关代码提交。

## 2026-10-15 原始张量本机同步已由用户取消

用户要求停止原始张量下载并删除本地原始包。本次已停止对应SCP与自动校验解压辅助进程，移除本机未完成tar（85229568字节）、head_transfer_check.npz（1843502字节）及同步辅助脚本。报告、图表、逐题JSON/CSV和分析结果保留；服务器原始NPZ保留，可作为恢复来源。此前“原始张量镜像同步中”状态由本条更正为“用户取消，本机原始文件已清理”，后续不自动下载该原始包。账本改动留本地。

## 2026-10-16 V1读写LR三任务结果

用户回传三任务completed/exit0：RSVQA-LR44 Test85.7657/AA86.6287（原V1 +0.7297pp，CoCoOp差-0.3798pp）；PathVQA45 Validation59.2427/YN90.944/FF27.6324（原V1 +0.7350pp）；SLAKE45完整双语Test76.93/C82.66/O73.13/K56.93/V79.86/EN78.61/ZH75.22（原V1 +0.62pp）。均固定epoch5，仅value_blocks/prefix_output LR3e-4。结合44，Path两seed均值59.05895（原58.92315），SLAKE77.36185（原75.92959）；SLAKE收益同向，Path收益随seed变化。完整路径和分项见EXPERIMENT_RESULTS.md；配对CI及训练元数据待核验，seed46待补。账本留本地。

## 2026-10-17 读写LR PathVQA三seed齐全

用户回传seed46五轮固定epoch5 Validation59.64/YN90.624/FF28.75、832图独立95%CI[58.18,61.09]，what23.8619/where67.4817；输出pathvqa/outputs/visual_selection_prefix/pathvqa_v1_read_write_lr3e4_norm_fixed_5ep_seed46_20261017_104312_1230。以当前显示精度，三seed Overall约59.2526±.3825（原58.8592±.4299），均值+.3934pp；FF约27.8667±.7926（原27.2602±.6074），均值+.6065pp。仅value_blocks/prefix_output LR3e-4。精确summary与配对CI待补；新LR为优先主配置候选，正式Test待固定配置评测，历史Test保留。

## 2026-10-17 新LR PathVQA正式Test三seed完成

用户回传44/45/46 Overall58.9225/59.3094/58.8629，均值59.0316±样本SD.2424；YN90.7991±.2272、FF27.2168±.6860。原V1 Test59.1209±.7169、YN90.8685±.4402、FF27.3260±1.0709。Overall均值差-.0893pp，三seed观察SD下降约66.2%；均值接近、观察波动缩小，where仍64.5011±4.3345。固定五轮epoch5 Test，仅读写头LR3e-4，1864963参数。精确Test路径/运行元数据及配对CI待补；全分项见完整账本，历史原版与Validation保持。


## 2026-10-17 论文配置身份同步

用户确认论文采用读写头LR3e-4为最终配置，原LR1e-4保留为基础配置。主表与分项表同时列两者；PathVQA最终Test三seed59.0316±.2424，SLAKE44为77.793696，RSVQA44为85.7657。结构消融、已有心脏/烧伤热图、对LoRA-r2的Test配对[1.498995,3.274050]及SLAKE错误审阅均明确对应基础配置。新增前1000题三层使用统计附录。此项为论文呈现更新，未新增训练或评分结果。最终配置对r2的Test配对待已有预测核验：本次SSH历史端口11254及本机配置端口31189均连接拒绝，未读取到新文件，保留现有分数来源边界。
## 2026-10-20 SLAKE最终LR V1与r2正式Test配对补齐

两者seed44、五轮固定epoch5，2094题/180图CPU核验及重算通过。最终LR V1 77.7937、r2 80.8023；V1−r2=−3.0086pp，图像簇配对95%CI[−4.4059,−1.6571]，10000次seed42；V1/r2独占69/132，共错333。相对基础V1差距5.2531缩至3.0086pp，OPEN净差46题、VQA50题，优势跨类型与中英语言。子组探索性，保留V1 batch2/16与r2 batch1/32差异。

固定40r2独占+20V1独占重新分层抽样，查看52原图/60题。内容/属性/部位和功能列表，以及措辞粒度共同造成官方分歧；多标签V/K/E/A为50/12/16/15，52题保留临床或参照不确定，不能外推原因比例或宣称知识是唯一原因。官方评分保持，旧LR分析独立保留。产物slake/outputs/cpu_final_lr_vs_r2_20261020/report.md及完整配对、逐题审阅和六案例；无新GPU/训练/推理。



## 2026-10-20 论文配置与高LR消融补录
PathVQA采用读写LR1e-4（Test59.1209±.7169，seed44为59.8006），SLAKE/RSVQA采用3e-4（77.7937/85.7657）。高LR消融C-qmap58.4119、Image-only58.4438、noVisual58.9871、B58.6835，相对完整58.8752的四项Overall配对区间均跨零，完整结果留附录。SLAKE采用最新2094题配对与60题/52图审阅；全部历史结果保留。


## 2026-10-21 高LR Visual18三seed与统一配置
用户回传完整/去Visual18三seed Validation均值59.2533/58.8326，去Visual18平均-0.4208pp；seed46 -1.1344，配对CI[-1.9537,-.3107]，Free-form -2.2974。支持保留18,432参数视觉提示（约.99%），收益有seed差异。论文改回三数据集统一读写LR3e-4，历史LR仅表格留档；消融呈现5/6待讨论，案例与CPU配对更新列入待办。详见主账本新增记录。
## 2026-10-22 最终LR投稿证据包完成

19套既有PathVQA产物已核验，四配置三seedValidation、正式Test三seed分项及全部题型配对存`outputs/paper_final_evidence_20261022_01/`。新LR seed44 Test相对r2+1.5032pp，10000次seed42图片配对CI[.6114,2.3947]；Validation相对C-static/A/B为+2.1409/+2.9717/+.1917，区间[1.2685,3.0074]/[2.0748,3.8366]/[-.6844,1.0574]。A/C-static保留组协议和初始化支持复用。已有新LR分支统计提取完毕；单次授权GPU完成固定心脏/烧伤六题18张地图，回答复用Test，原图/图版/图注/精确网格均已回传。心脏地图随问题变化小，烧伤变化较明显；案例保持定性边界。GPU例外已结束，无训练或全量重评。

## 2026-10-21 待用户启动：Image-only / C-qmap补seed

新增最简串行入口`pathvqa/run_v1_read_write_qmap_image_only_seeds45_46.sh`，Image-only45→46→C-qmap45→46。沿用高LR五轮V1及固定epoch5 Validation，逐seed配对；失败即停、不自动关机。CPU语法检查完成，尚无新成绩。


## 2026-10-22 Image-only与C-qmap补seed45/46完成
Image-only45/46 Overall55.9355/57.7409，C-qmap45/46为59.1948/59.7380。结合已有seed44，完整新LR三seed59.2533，Image-only57.3734（平均差约1.88pp），C-qmap59.1149（差约.14pp）。Image-only45/46 Overall配对区间均在零下；C-qmap三次Overall区间均跨零。完整输出路径、分项及用户回传CI见主账本。四项已完成，B/C-static/A各45/46继续待补。

## 2026-12-15 实验七，去掉推理短答指令

`qdpt7_no_instruction_seed44_epoch5_20261215`，PathVQA Validation，最终 LR V1 seed44/data42 固定 epoch5。仅去掉推理短答后缀，Overall 58.8752→60.5688%，净增 106/6259，+1.6936pp，图像簇配对 95% CI [1.1266, 2.2530]。Yes/No +0.9920pp，Free-form +2.3931pp，where +12.7139pp。where is this? 贡献 47 题，剔除后仍 +0.9789pp。回答平均 1.33→1.39 词。仅此固定模型验证集结果，保留投稿协议。配对结果在 `pathvqa/outputs/qdpt7_no_instruction_seed44_epoch5_20261215/paired_results.json`。

## 2026-12-15 实验七对照 LoRA-r8，qdpt7_lora_r8_no_instruction_seed44_20261215

PathVQA Validation，seed44 固定 epoch3，仅移除短答指令。Overall 59.3386% → 61.5434%（3714 → 3852/6259），+2.2048pp [1.5846, 2.8369]。同为无短答指令时 QDPT 减 LoRA-r8 为 -0.9746pp [-1.8612, -0.1412]，两者涨幅之差为 -0.5113pp [-1.3118, 0.2990]。固定模型的图像簇配对 95% 区间。 详见 `pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/lora_r8/paired_results.json`。

## 2026-12-15 实验七对照 CoCoOp，qdpt7_cocoop_no_instruction_seed44_20261215

PathVQA Validation，seed44 固定 epoch3，仅移除短答指令。Overall 57.4053% → 59.6261%（3593 → 3732/6259），+2.2208pp [1.6239, 2.8335]。同为无短答指令时 QDPT 减 CoCoOp 为 +0.9426pp [0.1457, 1.7039]，两者涨幅之差为 -0.5272pp [-1.2612, 0.2298]。固定模型的图像簇配对 95% 区间。 详见 `pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/cocoop/paired_results.json`。

## 2026-12-15 实验七对照 LoRA-r2，qdpt7_lora_r2_no_instruction_seed44_20261215

PathVQA Validation，seed44 固定 epoch5，仅移除短答指令。Overall 57.1018% → 61.1120%（3574 → 3825/6259），+4.0102pp [3.2529, 4.7898]。同为无短答指令时 QDPT 减 LoRA-r2 为 -0.5432pp [-1.4180, 0.3167]，两者涨幅之差为 -2.3167pp [-3.2485, -1.4174]。固定模型的图像簇配对 95% 区间。 详见 `pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/lora_r2/paired_results.json`。

## 2026-12-15 实验七对照 Static P20，qdpt7_static_p20_no_instruction_seed44_20261215

PathVQA Validation，seed44 固定 epoch3，仅移除短答指令。Overall 54.8650% → 59.0829%（3434 → 3698/6259），+4.2179pp [3.4084, 4.9825]。同为无短答指令时 QDPT 减 Static P20 为 +1.4859pp [0.6520, 2.3070]，两者涨幅之差为 -2.5244pp [-3.4605, -1.5700]。固定模型的图像簇配对 95% 区间。 详见 `pathvqa/outputs/qdpt7_baselines_no_instruction_seed44_20261215/static_p20/paired_results.json`。

## 2026-12-15 阶段一完成，PathVQA V1 逐题答案监督 90/10，seed44

PathVQA Validation，模型 seed44/data42，epoch5。对比相同提示条件下的原版 V1。有短答指令 58.8752% → 59.9936%（+1.1184pp，配对 95% CI [0.3781, 1.8627]），净增 70 题中 41 题来自 Where is this?。无指令 60.5688% → 60.9203%（+0.3515pp，[-0.3572, 1.0539]），判断题 +30、开放题 −8。单 seed，主要收益集中在带指令的高频问句。 服务器项目内输出 `pathvqa/outputs/阶段一/pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629/`。

## 2026-12-15 阶段二 B1 完成，PathVQA 读 3e-4 写 1e-4，seed44

B1 对阶段一，PathVQA Validation seed44 固定 epoch5。只把写入头基础 LR 从 3e-4 降至 1e-4。带指令 59.9936% → 59.0350%（−0.9586pp，配对 95% CI [−1.7004, −0.2023]），无指令 60.9203% → 60.1054%（−0.8148pp，[−1.5007, −0.1290]）。分别少对 60、51 题。保留阶段一作为当前对照。 输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段二/B1/pathvqa_v1_b1_answer90_stop10_read3e4_write1e4_5ep_seed44_20261215_164754_14635/`。

## 2026-12-16 阶段二 B2 完成，PathVQA 读 1e-4 写 3e-4，seed44

B2 对阶段一，PathVQA Validation seed44 固定 epoch5。只把三路 value_blocks 的基础 LR 从 3e-4 降至 1e-4。带指令 59.9936% → 58.4438%（−1.5498pp，配对 95% CI [−2.3122, −0.8108]），无指令 60.9203% → 60.1534%（−0.7669pp，[−1.4720, −0.0936]）。分别少对 97、48 题。带指令时参考为 oral 的题少对 57 题。阶段一仍为三种读写 LR 组合中两项成绩最高者。 服务器输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段二/B2/pathvqa_v1_b2_answer90_stop10_read1e4_write3e4_5ep_seed44_20261215_211410_22117/`。

## 2026-12-17 阶段一 C1 完成，PathVQA Q/K 归一化与逐层可学习缩放

固定 seed44/data42、epoch5 Validation。C1 对阶段一带指令 59.9936% → 59.6261%（−0.3675pp，配对 95% CI [−1.1716, 0.4497]），无指令 60.9203% → 60.9043%（−0.0160pp，[−0.7575, 0.7227]）。带指令判断题净增 38，开放题净减 61，其中 What is present? 净减 53。保留阶段一原始点积作为后续结构对照。 输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/C1/pathvqa_v1_c1_cosine_qk_answer90_stop10_lr3e4_5ep_seed44_20261217_100333_1415/`。

## 2026-12-18 PathVQA D1、D2、D3 写入头串行实验完成

PathVQA Validation，seed44/data42、固定第五轮，相同阶段一监督与 LR。对照带指令 59.9936%，无指令 60.9203%。

- D1 共享96 + 私有32，激活后共享加权求和、私有拼接。59.8019% / 60.9522%，净变化 -12 / 2 题。

- D2 V1 ReLU 后 192→32→192 GELU 残差，末层零初始化。59.5622% / 61.0641%，净变化 -27 / 9 题。

- D3 共享160 + 三路私有 Rank16 残差，零初始化上投影，激活后加权和。58.6835% / 60.2492%，净变化 -82 / -42 题。

D1、D2 的两种 Overall 差值区间均跨零。D2 无指令多对 9 题，两个高频问句贡献 +14，其余 −5。D3 带指令 −1.3101pp [−2.1492, −0.5024]。保留阶段一。输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/D/20261217_162406_11245/{d1,d2,d3}/`。

## 2026-12-18 PathVQA 共享 Value 诊断完成

`value_audit_seed44_epoch5`，带短答指令 Validation，seed44/data42，固定第五轮。V1、C1、D1、D2 依次为正常 60.0895/59.6261/59.8019/59.5622%，纯全局 58.7154/56.6225/58.7314/58.6356%，纯增量 55.9355/55.9674/55.8556/55.5840%，两倍增量 59.1948/58.8113/59.1788/58.8273%。12 个相对当次正常读取的 Overall 配对区间均在零下。去均值后跨层余弦下降，同图异问增量方向中位数仍接近。全局共同项解释部分表征相似性，冗余导致性能受限的假设待验证。V1 正常复测与原归档 239 条预测不同，净增 6 题，保留原成绩。输出 `/root/autodl-tmp/Qwen3-VL-modify-test/pathvqa/outputs/阶段一/value_audit_seed44_epoch5/`。

## 2026-12-18 PathVQA F1/F2 同图换问快筛完成

`question_audit_v1_seed44_epoch5_96`，阶段一 V1 seed44/data42 epoch5，短答 Validation 96 图 673 题。正常 60.6241%，只换 Query 59.7325%，只换 Gate 50.8172%，两者 49.9257%。Gate 相对 Query 低 8.9153 pp，配对图像聚类 95% CI [−11.740,−6.309]。三层合并后地图 TV 中位数 0.152/0.133/0.142。地图随问题变化，门控对本次换问更敏感，空间定位质量及重训练收益待验证。

## 2026-12-18 PathVQA 四种 Value 冻结诊断完成

`value_sources_v1_seed44_epoch5_96`，阶段一 V1 seed44/data42 epoch5，Validation 96 图 673 对。按空间 RMS 向量长度校正后，同图换问摘要差相对 final 的逐图配对中位比，5/11/17 层 DeepStack 为 0.7729/0.7644/0.9266，原始 Patch 为 1.4960/0.5494/0.8028。第 5 层 Patch 在 88/96 图超过 final，值得优先验证单层替换。去均值保持差向量。仅测表征，无生成、准确率或训练收益结论。

## 2026-12-18 PathVQA Patch 归一化诊断完成

`patch_norm_v1_seed44_epoch5_96`，阶段一 V1 seed44/data42 epoch5，Validation 96 图 673 对。Layer 11/17 的峰值方差通道均为零基索引 62（各 96/96），高范数前 1% 位置重合率中位数 100%。逐 Patch LN 后参与率秩 1.24→29.01、1.86→19.45。按空间 RMS 校正的换问变化相对 raw 提升到 2.43、1.93 倍，按原摘要范数校正的变化接近持平。冻结表征诊断，未生成答案，准确率未测。

## 2026-12-19 PathVQA E0-A、E0-B、E4-B 串行完成

PathVQA Validation seed44/data42 epoch5，带短答指令 / 无指令 Overall。E0-A 58.8592 / 60.1694%，较 V1 −1.1344 / −0.7509 pp，两区间均负。E0-B 59.7220 / 60.7286%，较 D2 +0.1598 / −0.3355 pp。E4-B 58.9072 / 60.2972%，较 E0-A +0.0479 / +0.1278 pp，较 V1 −1.0864 / −0.6231 pp。E4-B 可训练参数减少 304128，未证实保分。保留 V1 对照。

## PathVQA E4-B F1/F2 配对复测完成

`question_audit_e4b_seed44_epoch5_96`，PathVQA Validation 短答 seed44/data42 epoch5，复用 V1 的 96 图 673 对。E4-B 正常 60.3269%，只换 Query 60.7727%（+0.4458 pp），只换 Gate 52.4517%（−7.8752 pp），全换 52.1545%（−8.1724 pp）。三层 Patch 前10%位置重合率中位数 94.38/97.06/98.75%。门控主导，未证实独立 Value 增强 Query 的准确率贡献。

## Question Encoder 梯度分解首次运行失败

PathVQA question_grad_seed44_train256，V1 seed44/data42 epoch3 首次运行提交 618bf48，在首组 32 题完成前触发梯度校验，exit_code=1，无完整统计或准确率。摘要及编码器参数的闭合相对误差分别 4.16203e−8、1.253312e−4，后者超过 1e−4。

## Question Encoder 梯度分解精度修正后完成

PathVQA `question_grad_seed44_train256_strict` 成功，V1、D2、E4-B 第五轮编码器参数逐题 Gate/合并 Query 梯度范数比中位数 2.1462、2.9875、1.5508；每32题平均后中位数 4.4655、3.2659、2.5331。V1 与 E4-B 的 What 题分别 0.48753、0.21212，Where 题 2.97、5.6852。门控影响随模型和题型变化，未证明普遍冲突或写入瓶颈。

## 2026-12-21 W3 首阶段快筛完成

`w3_v1_seed44_epoch5` 阶段一 V1 seed44/data42 epoch5 冻结分组写入，短答 Validation 子集96图673题。λ=0/0.25/0.5/1 准确率60.6241/61.0698/60.3269/59.5840%，三个配对区间均跨零。λ=1 动态偏移参与率秩中位数1.01475，仅4题超过1.1。全量待完成。

## 2026-12-21 W3 完整验证完成

PathVQA `w3_v1_seed44_epoch5`，阶段一 V1 seed44/data42 epoch5 冻结干预，带短答指令 Validation 6259题，λ=0/0.25/0.5/1 Overall 60.0895/60.1534/60.0256/59.2427%。相对当次 λ0 净 +4/−4/−53 题。0.25 在快筛外5586题仅多对1题，1.0显著下降。未验证重新训练。

## 2026-12-21 W3 独立重训
PathVQA seed44/data42 epoch5 Validation，6/8/6 分组 λ=0.5。短答 60.6966%（较阶段一 V1 +0.7030pp），无指令 61.1599%（+0.2397pp），净增44/15题中判断题占44/14题。末轮训练动态偏移秩均值1.02248，保留候选，待比较 G1、G2。

## 2026-12-21 G1 独立重训
PathVQA seed44/data42 epoch5 Validation，Gate→问题摘要梯度乘0.25。短答59.6900%（较阶段一 V1 -0.3036pp），无指令60.2013%（-0.7190pp），开放题净少对27/30题。三层注意力熵均下降。暂缓该固定缩放方案。

## 2026-12-22 G2 独立池化
PathVQA seed44/data42 epoch5 Validation，独立 Gate 池化 +128。短答59.5303%（较阶段一 V1 -0.4633pp），无指令60.5848%（-0.3355pp），两项配对区间均跨零。末轮池化权重余弦0.996603，训练采样摘要余弦均值0.999975。WG 三组中 W3 两协议总分最高。

## 2026-12-22 W3 重训后推理残差消融
PathVQA seed44 epoch5 Validation，λ=0/0.25/0.5/0.75/1，短答 Overall 60.7605/60.9203/60.6966/60.6167/60.4569%，无指令 61.1280/61.1280/61.1599/61.1440/61.1919%。0.5 逐题复现。去掉残差净 +4/-2 题，所有相对0.5的总分配对区间均含零。单种子支持继续验证训练时分组、推理时共享。

## 2026-12-22 W3 写入梯度分解
PathVQA Train，seed44 epoch5 固定 W3，256题8组，Overall 不适用。六模块各8/8组，仅改前向引起的梯度向量变化均大于仅改局部反向。固定分组前向时加入分组反向，Layer11/17条件块梯度范数中位比0.959/1.090。建议优先验证前向保留残差、反向截断残差的对照。未重训。

## 2026-12-22 W3-F 单组重训
PathVQA seed44/data42 epoch5 Validation，W3 仅截断分组残差梯度。短答58.9711%，无指令61.1120%，较W3净 -108/-3 题。短答开放题 oral 和 liver 合计少对115题，其余开放题多对19题。末轮主导层从17转向5。保留完整W3为优先候选。

## 2026-12-23 V1-90/W3 seed44 补评
PathVQA 短答 Validation 五轮计划 epoch3/4/5，V1-90 57.1018/59.0510/59.9936%，W3 59.3386/60.0575/60.6966%。W3 领先逐轮收窄，开放题领先62/7/0题。两组第5轮均为已测最高。

## 2026-12-23 返修第一批 V1-90 seed45
PathVQA epoch5 Validation 短答60.1853%，较同种子投稿版+0.9426pp，无指令60.7765%。短答监督优化在44/45两个种子均有正收益。末轮门控以Layer5最高。

## 2026-12-23 返修第一批 2/5、3/5
PathVQA epoch5 Validation，W3-90 seed45 短答59.2427、无指令60.8404%，相对V1-90分别−0.9426、+0.0639pp，短答方向与seed44相反。V1-90 seed46 59.3705/60.7765%。两组均正常完成。

## 2026-12-24 09:11 PathVQA Validation 第5轮
W3-90 seed46 短答58.8433、无指令60.6646%，均低于同 seed V1-90。seed44 短答 W3 60.6966、C-qmap 59.7380、C-gate 58.7634%。两条问题通路的 Overall 配对差值区间均为正，C-qmap 的 Where 差值区间跨零。仅单 seed 消融，Image-only 验证中。

## 2026-12-24 09:19 Image-only 短答完成
PathVQA Validation seed44 第5轮，Image-only 59.0350%，完整 W3 高1.6616个百分点。三项短答消融完成，无指令复评另记。

## 2026-12-24 09:52 无指令复评前两组
PathVQA Validation seed44 epoch5，W3 61.1599%，C-qmap 60.7925%，C-gate 59.9137%。完整模型的 Overall 优势分别 +0.3675、+1.2462pp，只有后者图像配对95%区间为正。Where 相对 C-qmap 低0.7335pp，区间跨零。

## 2026-12-24 09:56 无指令三组完成
PathVQA Validation seed44 epoch5，Image-only 60.8084%，W3 高0.3515pp（图像配对95%区间跨零），Where 同分。单开动态 Query −0.8947pp，单开动态 Gate −0.0160pp，两者交互 +1.2622pp。单 seed 下存在正交互迹象，净提升仍待复现。

## 2026-12-24 A1 seed44 完成
PathVQA 无指令 Validation 第5轮 A1 60.8723%，较 W3 −0.2876pp，较 C-qmap +0.0799pp。Where 77.0171%，分别净多6题、3题，配对区间均跨零。保留 W3 对照，等待 A2。

## 2026-12-24 A2 seed44 完成
PathVQA 无指令 Validation 第5轮 A2 60.4090%，较 W3 −0.7509pp，较 A1 −0.4633pp。Where 77.2616%，较 W3 净多7题、A1 多1题，区间均跨零。该种子下优先保留 W3。

## 2026-12-24 E seed44 完成
PathVQA 无指令 Validation 第5轮 E 60.3930%，较 W3 净少48题，−0.7669pp；Where 74.5721%，净少4题。暂缓当前系数0.25的双路方案。

## 2026-12-24 D 和 W3/A1 地图诊断完成
D seed44 无指令 Validation epoch5 60.5688%，低于 W3 0.5911pp。96图673题 W3/A1 循环置换 −5.50/−7.28pp，同步乱序 −4.31/−5.65pp，单用17层 +0.30/−1.78pp，同图换问均 +0.59pp。空间对应关系有用，当前问题专属地图净收益未证实。W3 复测26项归档差异，净少3题。

## 2026-12-25 A1 夜间四组完成
无指令 Validation epoch5。SLAKE English seed44 A1 81.10%，C-qmap 81.58%，VQA 同为741/898，KVQA 净差−5。PathVQA A1 seed45 60.2013%，较 W3 −0.6391pp。seed44 A1 单层17和三层重训均60.8723%，各独占225题，单层节省299264参数。尚无稳定的动态 Query 或三层总体优势证据。
2026-12-25 PathVQA 无指令 Validation 对错翻转，A1 三层与单层450题，A1同构换种子458题，W3同构换种子433–464题。三层单层大部分差异在同题型内抵消，未证明容量冲突。
2026-12-25 W3 44/45/46 无指令 Validation 归一化投票三答不同回退44，3854/6259≈61.58%。三种子全错2115，训练完整答案频次≤5占1258，历史LoRA只救回其中3题。频次≥6的What全错667题中LoRA答对78题。
2026-12-25 W3 seed44 PathVQA 无指令 Validation 三层61.1599 vs 单层17 60.8883，净多17题中16题来自YN，Overall差值95%区间跨零。
2026-12-25 W3 PathVQA S2 不稳定673题中625题首选token变化。S1 三组平均60.7286/60.9682/60.9203均未超过seed44 epoch5的61.1599%。S5 全局梯度余弦中位接近0，高低频What在Gate出现局部负相关迹象。
PathVQA W3 seed44 Validation 开放题错2213题，预测为参考整词严格前缀29题，反向16题，另8题仅首冠词差异。前缀匹配包含实质遗漏，无法直接判对。
M1 PathVQA无指令seed44 W3 EM61.1599%，去首冠词61.2877%，词级F1 63.6039%，较C-qmap +0.495、Image-only +0.490、Single17 +0.381分，配对区间含零。
GQA-10K 非判断验证题中95.26%仅一个单词，训练存在更短整词前缀36/3162，PathVQA 514/3134。同图同题异答案GQA验证4组，PathVQA验证233组。
SLAKE 英文验证无同图同题异答，A1/C-qmap 严格前缀式短答0/2，训练同问覆盖997/1053，纯文本众数查表答对589题；相同问题跨图答案变化的821题可用于机制诊断。
GQA-10K 验证完整同问复用14.1%，前4词众数回退答对28.52%。同图双单对象问题对73.85%框IoU<0.1，具备区域干预条件，基座零样本水平尚未测量。
VRSBench 官方训练VQA 85813条，同文件名同规范化问题异答0组；内部10K/5K筛查，开放题单词85.50%，未见7.44%，但判断题yes占84.69%；未核验同源切片隔离。
M2 W3 44 开放题短答29中26复现同位停止，仅5题停止与正确续词gap≤1。开放题NLL较C-qmap和Image-only降低0.0301和0.0482，三层对单层无明确优势。
M2开放题首位接近的W3错题221中182后续教师强制含停止全中，首位窄胜的正确题同为221。EndoVis-18-VQLA核验完成，纯问题查表1600/2769。
W3 S4-B seed44 无指令Validation 60.8084%，相对W3净−22，开放题+4，判断题−26，Where+9。182候选救回57，原W3换seed45也救回56。
S4-A W3 seed44 PathVQA 无指令 Validation 60.4250%，较原版净−46，判断−28，开放−18，182候选救回56，221窄胜保住118。两组均未胜过原W3。
2026-12-25 cross6 GQA-10K Base 原问题 Validation EM 12.12%，参考为yes/no的1838题严格匹配32，离线首词诊断1415，格式影响大。
M2追加 PathVQA W3 seed44 开放题历史严格短答同位置复算停止26，续词第二8，gap≤1有5，后续含结束位全中2。范围有限。
M2 paired audit，PathVQA Val seed44 epoch5，W3/C-qmap共同错2081开放题，W3正文NLL低.04863，1129胜952负。多token优势集中在首位，开放题净多对5题。Single17开放NLL略低于W3。完整报告 M2_paired_audit.md。
cross6 EndoVis-18-VQLA Base 原问题 Validation EM 0/2769，无空答，2628条超过5词，器官题447例均未提及kidney或renal。
EndoVis-18-VQLA 验证集训练答案众数基线，题型45.36%，原问题57.78%（17键，去器官49.66%，位置47.29%），无需图像。
cross6 EndoVis W3 seed44 ep5 Val 62.95%，去器官55.81%，位置60.38%较原问题众数+13.09pp，状态51.25%低0.78pp。
cross6 seed44 ep5 Val W3/C-qmap EndoVis 62.95/62.44，状态+40位置−26；GQA-10K 73.08/73.42，净−17。两项总分配对区间均跨零，未观察到稳定空间Query增益。
2026-12-26 R1 PathVQA seed44 ep5 Val 无额外指令60.2812%，比W3 C-qmap净少32题，−0.5113pp，配对区间跨零，未达标。
R1 CPU诊断，新增分支154个日志点都有梯度，192维门跨问题中心化PC1 99.34%，同模型层门预测通道门按问题分组5折R² .9758；R2 ep4 96维门对应99.53%/.9940。问题摘要训练后高度集中，功能或因果仍需干预。
PC1离线复核，只保留均值和第一主轴时 R1/R2 新门值相对跨题方差的残差平方占比0.244%/0.336%，尚无干预后答案分数。
2026-12-26 R2 epoch5 PathVQA seed44无指令Val 60.8244%，相对C-qmap净+2（Free+18 YN−16）。PC1干预96图673题，C-qmap/R1/R2仅留均值+PC1净−1/−1/−2题，去PC1净−24/−34/−40，仅均值净−27/−32/−40。已训练分支高度依赖第一方向，尚不能推出集中有害。
SLAKE EN C-qmap seed44 ep5 CPU诊断，摘要PC1 59.89%，前二89.37%，验证1053题均Layer11权重最大；固定均值门控TV .01243，前二重构TV .00026。未复现PathVQA近一维集中，层权重变化小，尚无干预分数。

2026-12-26 slgate_726cad0 SLAKE English Val C-qmap seed44 epoch5，S0复现归档，S1固定训练平均问题摘要，均859/1053=81.58%，18题变化，5对5错。
S2 固定训练门控均值860/1053=81.67%，改对4改错3，较S0多对1题。
S3 三层均分856/1053=81.29%，改对3改错6。三个干预Overall按图配对95%区间均跨0，当前SLAKE检查点推理对动态门控依赖弱。
2026-12-26 R3-A PathVQA seed44 epoch5无指令验证61.1120%，比C-qmap净多20题（YN+8，Free+12），+0.3195pp，图聚类配对95% CI [−0.325,0.959]，未达+1pp。
2026-12-26 23:32:22 R3-B PathVQA seed44按要求中止，670/3075步，未产生验证成绩。
2026-12-26 PathVQA无指令seed44归档，W3/r2/r8/CoCoOp在822道未见参考题只对3/6/6/5，811题均错。LoRA相对W3无冲突开放题净多50/40题，其中46/38来自训练出现≥6次的参考。尚不能推断相对Base的泛化损失。
2026-12-27 Base无指令PathVQA 6259题均生成至32 token，官方EM 0，首词YN正确1757/3125。未见822题含参考12，W3为9，格式差异使遗忘未定。9份微调正误分歧1292题，R3-A与W3-44翻转421题中298也属W3种子间分歧。
2026-12-27 GQA-10K seed44验证 CPU重算 W3/C-qmap 73.08/73.42%，低重叠异答案8540对均答对率52.62/53.21%，差−0.585pp按图CI [−2.834,1.812]，其中双属性1915对差+0.470pp区间跨零。尚无动态空间Query稳定优势，不能外推到层门控。
2026-12-27 gate4 C-qmap45/46 60.2333/60.6007%，Image-only45 60.4569%。W3对C-qmap三种子均正，均+0.3462pp图配对95%区间跨零，Where均−0.652pp。C-qmap对Image-only前两种子均略低，待46。
2026-12-27 13:05 gate4完成，Image-only46为60.2492%。W3较Image-only净+22/+24/+26题，三种子均+0.3834pp，按图95%区间跨零，YN+0.5867区间为正。C-qmap仅+0.0373pp。待C-gate完成后检验交互。
2026-12-27 C-gate45 PathVQA无指令59.5782%；空间Query效果随Gate从固定到动态由−0.8787变为+0.6071pp，交互+1.4859pp [0.4172,2.5527]。44、45均为正交互；W3相对Image-only三种子平均+0.3834pp区间仍跨零。
2026-12-27 C-gate46 PathVQA无指令59.9936%，交互+0.3195pp，单种子区间跨零。三种子交互同向，均+1.0225pp，固定种子图配对95% CI [0.4639,1.5597]。W3三种子Overall均第一，对Image-only均+0.3834pp区间跨零。
2026-12-27 W3三层独立Visual18 PathVQA seed44五轮无指令Validation 60.5528%，原W3 61.1599%，差−0.6071pp，配对95% CI [−1.3353,0.0970]。YN净−37，开放−1（Where +10、What −8），当前优先保留仅17层注入。
2026-12-27 W3 三层独立 Visual18 按用户指令跳过第2项，seed45训练460步后停止，46未启动，均无验证成绩。第6项删除Visual18已接续。
2026-12-28 PathVQA W3 删除Visual18 seed44/45/46 五轮无指令Validation为60.4250/60.6966/60.8564%。保留版均值60.8883% vs 删除60.6593%，原版逐seed净+46/+9/−12题，均+0.2290pp，固定三seed图配对95% CI [−0.1902,0.6299]。对错变化量与换seed接近，当前支持将Visual18作为成本较低的经验配置，独立增益仍不确定。
2026-12-28 PathVQA W3 seed44五轮无指令Validation，原版5/11/17为61.1599%，等参数三头17/17/17为61.0481%，单头17为60.8883%。原版比三头17净多7题，+0.11184pp，图配对95% CI [−0.52650,0.74814]，YN +11、开放−4，What和Where净差均为0。多层来源优势未确定。
2026-12-28 PathVQA W3 seed44无指令Validation，7/15/23为60.1054%。原版5/11/17净多66题（YN +29、Free +37），+1.05448pp，图配对95% CI [0.37702,1.72034]。17/17/17也净多59题，+0.94264pp [0.23861,1.64265]。支持保留原版取层，单seed不足以确定多层互补或DeepStack对齐的独立收益。
2026-12-28 PathVQA W3 seed44 五轮无指令Validation，11/11/11 得61.0641%（3822/6259），原版5/11/17净多6题，+0.09586pp，按图配对95% CI [−0.63454,0.80838]。17/17/17净少1题，7/15/23净少60题。单seed下跨层优势仍不明确。
2026-12-28 PathVQA W3 T2-A seed44 64维标准线性两轮，从头训练后无指令Validation 58.9232%（3688/6259），相对五轮61.1599%净少140题（YN −79、Free −61），−2.23678pp，按图配对95% CI [−2.96868,−1.48288]。T2-A训练67分12秒。
2026-12-28 PathVQA W3 T2-B seed44 两轮分组调度无指令Validation 59.1149%（3700/6259），比T2-A净多12题（YN +16、Free −4），+0.19172pp，按图配对95% CI [−0.41308,0.80583]。比五轮少128题，−2.04506pp [−2.78774,−1.33240]。当前两种两轮训练均明显落后五轮。
2026-12-28 PathVQA W3 T3-A seed44 三轮标准线性无指令Validation 59.5303%（3726/6259），比T2-A净多38题，比T2-B净多26题。相对五轮净少102题（YN −52、Free −50），−1.62965pp，按图配对95% CI [−2.32643,−0.90229]。当前64维下五轮仍领先。
2026-12-28 PathVQA W3 T3-B seed44 按指令在360/1845步停止，无验证成绩。固定五轮进入H5，跳过128维短训练和容量与日程交叉比较。
2026-12-29 PathVQA W3 H5 seed44 五轮无指令Validation，32/64/128/512维分别为60.1853/61.1599/60.2812/60.5848%。32、128、512维相对64维净少61、55、36题。512维第5轮训练loss降至0.68778（64维0.71827），YN −48题、开放+12题，总分−0.57517pp，按图配对95% CI [−1.23633,0.09477]。当前固定3e-4下64维总分最高，扩宽未带来稳定验证收益。
2026-12-29 PathVQA W3 H1 seed44 读写1e-4，五轮无指令Validation 59.8338%（3745/6259），YN 91.8080、Free 27.9515。相对3e-4净少83题，−1.32609pp，按图配对95% CI [−2.07309,−0.55724]。YN −38题，Free −45题，其中Where −21题。
2026-12-29 PathVQA W3 H1 seed44 读写2e-4，五轮无指令Validation 59.9297%（3751/6259），YN 92.0320、Free 27.9196。比1e-4净多6题，较3e-4净少77题，−1.23023pp，按图配对95% CI [−1.90859,−0.50773]。YN −31题，Free −46题，其中What −41题。
2026-12-29 M3 PathVQA seed44 无指令 Validation，抽样 seed42 的 300 开放题，GPT-6 Luna 文本双评与分歧复判。W3/C-qmap/Image-only/CoCoOp/LoRA-r2 原 EM 86/86/87/84/88 题，补分 7/9/8/8/5 题。W3 与 C-qmap 的增量差 −0.67pp，图配对95%区间 [−2.03,0.65]。两题参考仅 “this” 仍获宽判，去掉这两题的补分后 W3 +5、C-qmap +7。保留原 EM。详见 pathvqa_semantic_audit_300/report.md。
2026-12-29 PathVQA W3 H1 seed44 读写5e-4，五轮无指令Validation 60.9203%（3813/6259），YN 92.0960、Free 29.8341。较3e-4判断题−29、开放题+14，净少15题，−0.23965pp，按图配对95%区间 [−0.97724,0.48488]。H1四档中3e-4末轮Overall最高（61.1599%），按04保留原配置。
2026-12-29 PathVQA W3 H4 seed44 问题摘要64维，五轮无指令Validation 60.8404%（3808/6259），YN 92.3200、Free 29.4512。相对原版128维减少201,408个参数，判断−22题、开放+2题（Where +9），Overall −0.31954pp，按图配对95%区间 [−1.07324,0.44911]。当前128维总分领先，待256维。
2026-12-30 PathVQA W3 seed44 五轮无指令Validation，H4 256维60.1694%（3766题，YN −38、Free −24），64/128/256维以原128维61.1599%最高。H2 P10为59.9617%（3753题，YN −69、Free −6），P30为61.4635%（3847题，YN +14、Free +5），均相对P20。P30按04入选，+0.30356pp，图配对95%区间 [−0.36915,0.97945]，no +15、Where +10、What −8。单seed，增益稳定性待验证。
2026-12-30 PathVQA W3 H2 P40 seed44 五轮无指令Validation 61.3517%（3840/6259），YN 93.2800、Free 29.5150。比P20净多12题，比P30净少7题（YN −6，Free −1），相对P30 −0.11184pp，图配对95%区间 [−0.82048,0.58259]。末轮训练loss从P30的0.70558降至0.67071。当前P30领先，待P50。
2026-12-30 PathVQA W3 H2 P50 seed44 五轮无指令Validation 60.8883%（3811/6259），YN 92.7680、Free 29.1002。较P40净−29题，−0.46333pp [−1.13636,0.25116]，较P30净−36题（判断−22、开放−14），−0.57517pp [−1.30970,0.20593]，均为图配对95%区间。H2五档按04选P30（61.4635%），单seed回落尚待复现。
2026-12-30 PathVQA W3 H3 Visual9 seed44 固定P20，五轮无指令Validation 60.1853%（3767/6259），YN 92.1600、Free 28.3025。较Visual18净少61题（判断−27、开放−34），−0.97460pp，按图配对95%区间 [−1.70512,−0.22585]。较Visual0净少15题，当前Visual18领先，待Visual36。
2026-12-31 PathVQA W3 H3 Visual36 seed44 固定P20，五轮无指令Validation 60.2013%（3768/6259），YN 91.8080、Free 28.6854。较Visual18净少60题（判断−38、开放−22），−0.95862pp，按图配对95%区间 [−1.66612,−0.25511]。Visual0/9/18/36 依次为60.4250/60.1853/61.1599/60.2013%，按04入选Visual18。已有P30+Visual18 seed44末轮61.4635%，3/4/5轮权重均在。

2026-12-31 PathVQA p30_confirm 前四组，W3 P30 追加 seed45/46 为 60.2173/59.8818%，连同初筛 seed44 的 61.4635% 得 60.5208±0.8334%，P20 为 60.8883±0.2511%。两种长度三个种子均选第5轮。P30 相对 P20 净变化 +19/−39/−49 题，45、46 合计少88题，其中开放题少68题。seed44 第5轮 P20/P30 对 LoRA-r2 净多3/22题，按图配对95%区间均跨零。LoRA-r2 选轮中。

2026-12-31 09:39:52 +08 PathVQA select_lora_r2 seed44 第3/4/5轮 59.7699/60.7445/61.1120%，与 W3 两种长度共七组均选第5轮。同种子 W3 P20 较 LoRA-r2 多3题，P30 多22题，配对95%区间均跨零。W3 使用90/10，LoRA 使用原始监督。

2026-12-31 PathVQA CoCoOp-style P20 seed44/data42 原始监督，均选第5轮。h354 为60.4090%（YN 91.0080，Free 29.8979），h160 为60.1534%（91.1360，29.2597），扩容净增16题，+0.25563pp [−0.42095,0.93309]。W3 P20 90/10 61.1599%，对 h354 净增47题（判断+63、开放−16），+0.75092pp [0.01611,1.46205]，对 h160 净增63题，+1.00655pp [0.25019,1.70492]。单种子验证集，按图配对95%区间，监督不同。

2027-01-01 PathVQA 第15c项完成。无指令 Validation，seed44–46 按第3/4/5轮选轮，LoRA-r2 seed46 选第4轮 61.0002%，其他八组均选第5轮。W3 P20 60.8883±0.2511%，CoCoOp h354 60.2386±0.2175%，LoRA-r2 61.0108±0.0963%。W3 对 h354 三个种子均领先，均值差 +0.64973pp [0.16777,1.12570]，对 LoRA-r2 −0.12249pp [−0.69873,0.46972]。固定种子下按图配对95%区间。W3 判断题均值最高，LoRA 开放题最高。

2027-01-01 SLAKE-English W3 P20 seed44 第17项完成。1e-4、2e-4、3e-4、5e-4 第五轮英文短答 Validation 依次 79.20%、79.96%、79.39%、80.06%。按正确数选 5e-4（843/1053，CLOSED 87.68、OPEN 74.96）。对 2e-4 仅净增 1 题，+0.09497pp [−1.57263,1.79415]，对 3e-4 净增 7 题，+0.66477pp [−0.99471,2.26849]。均为单种子验证集结果。

2027-01-01 SLAKE-English W3 P20 seed44 第5轮无指令验证，1e-4 为839/1053（79.68%），比英文短答多5题，CLOSED −8、OPEN +13。

2027-01-01 SLAKE-English W3 P20 seed44 第5轮无指令验证全部完成。2e-4、3e-4、5e-4 分别 859/1053（81.58%）、862/1053（81.86%）、863/1053（81.96%），比英文短答多 17、26、20 题。两种模板均由 5e-4 领跑，无指令比 3e-4 多 1 题，CLOSED +7、OPEN −6，配对差 +0.09497pp [−1.38635,1.56250]。

2027-01-01 第18项 SLAKE-English seed44 无指令 Validation 选轮。W3 P20 5e-4 第5轮 863/1053（81.96%），LoRA-r2 第5轮 869（82.53%），CoCoOp h354 第4轮 858（81.48%）。W3 比 r2 少6题，比 h354 多5题。W3 CLOSED 最高 88.63%，r2 OPEN 最高 80.67%。

2027-01-02 SLAKE-English 第19项主对照 Validation seed44–46 选轮。W3 P20 81.9880±0.4282%，LoRA-r2 82.0513±0.4140%，CoCoOp h354 82.2096±1.1007%。W3 对 r2、h354 Overall −0.0633、−0.2216pp，固定种子按图配对95%区间均跨零。CLOSED +3.0016、+2.2117pp，OPEN −2.1131、−1.8489pp，分项区间均未跨零。验证集结果，尚待测试集确认。

2027-01-02 PathVQA Single17 seed44 第3轮无指令验证59.1468%，低于第5轮60.8883%，第4轮在跑。

2027-01-02 PathVQA Single17 seed44、45 均选第5轮，无指令 Validation 均为3811/6259（60.8883%）。相对同种子 W3 分别少17题、多3题。两种子均值差 −0.1118pp，待46补齐。
