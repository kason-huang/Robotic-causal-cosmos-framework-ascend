# 项目架构与实现分析：面向后续开发的代码导读

> 分析日期：2026-10-23～2026-10-24。代码基线：`291e9941270403851211bec4aacc1d1512808a51`。
> 本文基于当前工作树的目录盘点、配置追踪和关键源码阅读，覆盖训练、推理、数据、因果动作、Ascend、测试与开发入口。它不是本次端到端运行报告；已有文档中的性能和成功案例属于历史记录，不能代替当前环境验证。分析时工作树已有 `AGENTS.md` 修改。

## 阅读导航

- 理解项目定位与总体结构：第 1～3 节。
- 理解一次训练如何执行：第 4～6 节。
- 接入机器人数据、修改动作模型：第 7～9 节。
- 修改推理和部署：第 10～11 节。
- 处理多卡、权重和 Ascend：第 12～13 节。
- 开始开发及判断风险：第 14～17 节。

## 1. 项目解决什么问题

这是基于 Cosmos3 的多模态世界模型训练与推理代码库。在通用框架上，当前分支重点增加了**因果视频生成、机器人动作建模，以及 Ascend NPU 执行与性能优化**。

它不是直接控制所有机器人的通用应用，也不包含完整的数据采集、机器人驱动和生产运维系统。主要工作是把文本、视频、状态、动作组织为模型可消费的序列，完成训练，并通过批处理或服务接口输出生成结果。

| 能力层         | 当前主要实现                                               | 使用边界                                |
| -------------- | ---------------------------------------------------------- | --------------------------------------- |
| 通用生成与理解 | `OmniMoTModel`、VLM 主干、多模态生成投影、Flow Matching    | 能力随实验配置、权重和依赖而异          |
| 因果视频训练   | `OmniMoTCausalModel`、双流 teacher forcing                 | 当前验证器限制为纯视频 T2V 训练         |
| 因果动作训练   | `OmniMoTCausalActionModel`、统一模板、实测状态、混合数据源 | 独立任务路径，不与纯视频样本任意混装    |
| 因果视频推理   | 按块去噪、`GenKVCache`                                     | 当前要求单样本 Text+Image，限制 CP/CFGP |
| 动作交互推理   | `CausalActionSession`、动作解码与执行反馈                  | 调用方需要提供数据适配和真实执行接口    |
| 生态集成       | Transformers、vLLM 包装，Ray、Gradio、策略服务脚本         | 通用集成不自动覆盖本分支的全部因果扩展  |

源码入口：[`OmniMoTModel:89`](../../cosmos_framework/model/generator/omni_mot_model.py#L89)、[`OmniMoTCausalModel:42`](../../cosmos_framework/model/generator/omni_mot_causal_model.py#L42)、[`OmniMoTCausalActionModel:23`](../../cosmos_framework/model/generator/omni_mot_causal_action_model.py#L23)。

### 1.1 先理解四个概念

- **世界模型**：根据条件建模环境演化，例如从文本和初始画面生成未来视频；加入动作条件后可以建模动作与视觉变化的关系。
- **UND / GEN**：UND 是理解侧的文本及多模态上下文；GEN 是生成侧待预测的视觉、动作等表示。二者在网络中有不同参数通路，并通过注意力交互。
- **MoT**：这里指 Mixture of Transformers 的理解/生成双通路。参数名中的 `moe_gen` 表示生成通路；不能仅凭这个名字推断整个模型必然使用稀疏 MoE 路由。
- **Causal**：这里主要指时间上的可见性约束和按块生成，不等同于实现了结构因果模型、因果发现或干预效应估计。

双通路实际实现位于 [`unified_mot.py`](../../cosmos_framework/model/generator/mot/unified_mot.py)，生成网络包装位于 [`Cosmos3VFMNetwork:134`](../../cosmos_framework/model/generator/mot/cosmos3_vfm_network.py#L134)。

## 2. 总体架构

![图 1：项目整体架构，展示配置、数据、模型、训练和推理的关系](figures/architecture-overview.png)

*图 1：先按配置、数据、模型、执行四层建立全局认识。图中 velocity 指去噪表示空间的速度场，不是机器人运动速度；下方重复的模型框表示 Trainer 调用同一个模型层，而非新增一套模型。*

```mermaid
flowchart TD
    A[启动脚本 / TOML / Sources JSON] --> B[Pydantic 校验与 Hydra 配置组合]
    B --> C[Dataset / Reader / Transform]
    C --> D[分片、混合、Packing、Collate]
    D --> E[ImaginaireTrainer]
    E --> F[OmniMoTModel 及因果子类]
    F --> G[文本编码 / 视频 VAE / 动作与状态投影]
    G --> H[SequencePlan 与 PackedSequence]
    H --> I[MoT 网络与 Attention 后端]
    I --> J[速度场预测与 Loss]
    J --> E
    E --> K[Callbacks / DCP Checkpoint / 日志]
    K --> L[OmniInference 或动作 Session]
    L --> F
    L --> M[视频、动作、文本及服务响应]
```

可以把项目分成五个相对稳定的边界：

1. **配置层**决定构建哪个实验、模型、数据源和训练器。
2. **数据层**定义原始数据的语义、时序对齐、变换及 batch 组织。
3. **模型层**负责表示转换、加噪、注意力可见性、预测与损失。
4. **执行层**负责迭代、多卡、优化器、断点恢复与回调。
5. **推理层**负责加载、参数解析、采样、解码和对外接口。

边界并非完全隔离。例如 `OmniMoTModel` 同时承担训练和采样，`inference/common/` 也被其他入口复用。开发时应以实际调用链判断依赖，避免只按目录名推断职责。

## 3. 仓库地图与规模

当前 Git 跟踪的 Python 文件为 **815 个**，其中 **103 个文件名以 `_test.py` 结尾**。这是文件数量，不是测试用例数或通过数量；主包 745 个、内置 LeRobot 41 个，其余分布于集成包、工具和测试等位置。

```text
cosmos_framework/
  scripts/              训练、推理、权重转换、策略服务等入口
  configs/              TOML schema、基础配置、实验注册与默认值
  data/generator/       视频/动作读取、变换、数据流与序列组织
  data/reasoner/        理解类任务的数据处理
  model/generator/      多模态模型、因果模型、MoT、损失与采样器
  model/attention/      通用 Attention 分派及 CUDA/NPU/参考后端
  model/tokenizer/      视觉等模态的编码/解码组件
  trainer/              通用训练循环
  checkpoint/           DCP 保存、加载及相关存储支持
  callbacks/            日志、梯度、采样、数据状态与性能记录
  inference/            参数、模型包装、采样接口、Ray 与动作 Session
  simulation/           LIBERO 等仿真相关实现
  auxiliary/            Guardrail 等辅助能力
  utils/                配置、分布式、设备、优化器和公共工具
  tools/                FLOPs 与可视化等包内工具
lerobot/                仓库内置的 LeRobot 实现
packages/               transformers-cosmos3、vllm-cosmos3
examples/               任务配方与启动脚本
inputs/                 通用推理输入样例
tools/                  动作统计与 Ascend 性能分析脚本
tests/data/             测试素材；其他测试大量与源码同目录
docs/                   使用说明、实现导读与实验报告
```

`docs/code_structure.md` 中带 `[planned]` 的 `algorithm/`、`controller/`、`workers/` 等顶层目录当前并不存在。实际损失实现已经放在 `model/generator/algorithm/loss/`，不能把规划位置当成已实现模块。参见[现有结构说明](../code_structure.md)。

## 4. 配置系统：用户配置怎样变成运行对象

### 4.1 主入口与解析顺序

主训练入口是 `python -m cosmos_framework.scripts.train --sft-toml=<recipe>`。其核心解析过程是：

```text
TOML 原始内容
  → SFTExperimentConfig.model_validate()
  → 根据 job.task 选择 vfm / vlm 基础配置
  → build_hydra_overrides() 转换字段路径
  → experiment=<名字> 选择已注册实验
  → 应用 TOML 派生的 overrides
  → 最后应用命令行 overrides
  → 得到 Config，validate() 后 freeze()
  → 实例化模型、数据加载器与 Trainer
```

实现依据：[`SFTExperimentConfig:860`](../../cosmos_framework/configs/toml_config/sft_config.py#L860)、[`load_experiment_from_toml:889`](../../cosmos_framework/configs/toml_config/sft_config.py#L889)、[训练入口](../../cosmos_framework/scripts/train.py)。

注意以下三个细节：

- 大多数结构化配置禁止未知字段；加一个 TOML 参数通常需要同时修改 schema 和到内部配置的映射。
- loader 根据原始 TOML 构建 overrides；**没有显式填写的字段通常继续继承基础实验值**，不是把全部 Pydantic 默认值覆盖进去。
- `[custom]` 是自由结构的扩展区，在 Hydra 解析之后注入；其内部不做常规字段校验，也不能依赖这里进行 `${...}` 插值。

### 4.2 两层配置的分工

- `examples/**/*.toml`：实验的可读参数，包括训练长度、精度、优化器、数据预算等。
- `configs/base/experiment/`：真正的对象装配，通过 LazyCall / Hydra 把类与依赖组合起来。
- `configs/base/defaults/`：注册 `mot_causal_fsdp`、`mot_causal_action_fsdp` 等模型组。
- `examples/action_pretrain/sources/*.json`：动作来源、Reader、读取规则、统计路径和来源采样权重。

动作实验的实际注册文件是 [`action_causal_midtrain_edge.py`](../../cosmos_framework/configs/base/experiment/action/posttrain_config/action_causal_midtrain_edge.py)，不是与 TOML 同目录的 Python 文件。

仓库还保留 [`scripts/_train.py`](../../cosmos_framework/scripts/_train.py) 的 YAML 驱动入口。它与 `train.py` 的参数、输出目录及初始化顺序有差别；新开发优先沿用当前示例实际调用的入口。

## 5. 一次训练迭代的完整链路

### 5.1 Trainer 管什么

[`ImaginaireTrainer.train:195`](../../cosmos_framework/trainer/__init__.py#L195) 负责模型就位、优化器与 scheduler 初始化、checkpoint 恢复、取数据、梯度累积、参数更新、保存、验证和回调触发。

其重要语义是：**iteration 在完成一次实际优化器更新后增加**。设置 `grad_accum_iter` 后，一个 iteration 可以包含多个取数和前后向过程。加载器若提供 `set_start_iteration`，恢复位置会考虑梯度累积倍数。

[`training_step:338`](../../cosmos_framework/trainer/__init__.py#L338) 管梯度执行；模型的 `training_step` 管预测与损失。不要把二者当成同一个层次。

### 5.2 模型内部做什么

以 [`OmniMoTModel.training_step:852`](../../cosmos_framework/model/generator/omni_mot_model.py#L852) 为主线：

1. 文本处理与条件 dropout，构造输入文本 token。
2. 从 batch 获取或构造 `SequencePlan`，描述模态、条件位置和序列语义。
3. 视频经视觉 tokenizer / VAE 编成 latent；动作保留连续数值表示并进入对应投影。
4. 准备历史状态，以及 teacher-forcing 的分块与历史窗口几何。
5. 采样噪声等级与 timestep，构造带噪数据和目标速度。
6. 打包文本、视觉和动作位置，设置时间/空间位置编码与条件信息。
7. 因果子类通过 hook 扩展 clean/noisy 流或动作状态流。
8. 网络 forward，输出各模态速度预测。
9. 计算各模态 Flow Matching loss 及配置启用的辅助损失。
10. 将输出与标量 loss 返回 Trainer，由 Trainer 继续 backward 和更新。

概念上，Rectified Flow 使用：

```text
x_sigma = (1 - sigma) * x_clean + sigma * epsilon
target_velocity = epsilon - x_clean
loss = 加权的预测速度与目标速度的平方误差
```

它与“直接回归下一帧像素”不同：模型学习给定噪声等级下的速度场，推理时通过采样器多次调用网络完成去噪。

损失源码：[`compute_flow_matching_loss`](../../cosmos_framework/model/generator/algorithm/loss/flow_matching.py)。condition mask 会排除已知条件；因果动作路径还按有效动作维度处理 loss，并启用 active 元素归一化。部分 rank 没有该模态监督时保留零值 dummy loss，以维持计算图的一致性。

### 5.3 为什么网络又包了几层

| 对象                       | 主要职责                                            | 修改时应关注                    |
| -------------------------- | --------------------------------------------------- | ------------------------------- |
| `OmniMoTModel`             | tokenizer、训练目标、加噪、采样和权重生命周期       | 训练/推理共用逻辑较多，影响面大 |
| `OmniMoTCausalModel`       | 纯视频因果训练 hook 与 GenKVCache 推理              | T2V 训练和 I2V 推理的约束不同   |
| `OmniMoTCausalActionModel` | 动作/视频时间对齐、状态 metadata、有效维度 loss     | 不应放松视频子类约束来混用任务  |
| `Cosmos3VFMNetwork`        | 模态输入/输出投影、timestep embedding、MoT 网络调用 | 视觉 latent 和动作向量的接口    |
| `CausalActionNetwork`      | 共享动作投影、状态投影与状态模态 embedding          | 模型不解释具体机器人字段语义    |
| `unified_mot.py`           | UND/GEN 双通路 Transformer、QKV、RoPE、MLP          | 注意力可见性与不同主干兼容      |

网络通过 `vae2llm/llm2vae` 连接视觉 latent 和主干 hidden state，通过 `action2llm/llm2action` 连接动作空间。因果动作网络另外使用 `state2llm` 表达每块实测状态；它使用跨来源共享动作投影，与基础网络的 DomainAwareLinear 方案不同。参见 [`Cosmos3VFMNetwork:134`](../../cosmos_framework/model/generator/mot/cosmos3_vfm_network.py#L134) 与 [`causal_action_network.py`](../../cosmos_framework/model/generator/mot/causal_action_network.py)。

### 5.4 主链路之外还有哪些实现

- **理解类任务**：`configs/base/reasoner/`、`data/reasoner/` 和 `scripts/reasoner/` 提供另一类实验与数据入口，包括 VideoPhy-2、LLaVA-OneVision 等配方；主干实现包含 Qwen3-VL、Qwen3-VL-MoE、Nemotron 与 Edge 相关组件。它们通过配置选用，不是一次训练默认全部构建。
- **声音生成**：基础模型有 sound tokenizer、独立投影、噪声调度和 loss；当前纯视频/因果动作子类则拒绝 sound。通用模型有某个模态，不意味着因果组合已经支持该模态。
- **蒸馏**：`model/generator/distillation/` 包含 DMD2、损失与优化器等实现，应从相应配置追踪，不能当作标准 SFT 的默认优化步骤。
- **LoRA、量化和 prompt upsampling**：分布在模型工具、配置与推理辅助路径；是否启用取决于实验和 setup。上采样 prompt 与视频生成本体是不同阶段。
- **可视化与数据转换**：`cosmos_framework/tools/`、caption/JSONL 转换脚本服务于准备、检查和调试，不在每一步训练中全部运行。

这些旁支已有实现，但本文的逐步推导聚焦当前分支最关键的 Edge 因果视频与动作路径；不将静态模块存在解读为所有模式、后端组合均已运行验证。

## 6. 数据系统：原始样本怎样进入模型

### 6.1 两套加载组织方式并存

通用重构路径 [`CosmosDataLoader`](../../cosmos_framework/data/generator/dataflow/loader.py) 把工作拆成四个角色：

```text
DataDistributor → RawItemProcessor → SampleBatcher → BatchCollator
  rank/worker分片     单样本变换         按预算组批        汇总为模型batch
```

例如 `MapDistributor`、`IterableDistributor` 负责来源与分片，`PoolPackingBatcher` / `SequentialPackingBatcher` 负责不同组批策略。这样可以分别替换数据读取、变换和 packing，而不重写全部加载器。

另一套 [`joint_dataloader.py`](../../cosmos_framework/data/generator/joint_dataloader.py) 仍包含 `RankPartitionedDataLoader`、`PackingDataLoader` 等实现。**当前因果动作实验实际使用后者**，不能因为有新 DataLoader 就认为全部实验已迁移。

packing 关注的是 token/序列预算，而不只是样本数。视频越长、分辨率越高，latent token 越多；teacher forcing 还会扩展序列结构，所以原始视频帧数不等于最终 attention 长度。

恢复方面，通用 dataflow 在 map-style 样本上记录 worker、epoch 和 stream 位置。重排 packing 与多样本 batch 可能无法用单个位置无损恢复；实现会拒绝部分非连续组合，不能简单删掉校验。参见 [`loader.py`](../../cosmos_framework/data/generator/dataflow/loader.py)。

### 6.2 视频数据与 LeRobot 视频路径

- JSONL 类本地 SFT 数据：[`local_datasets/sft_dataset.py`](../../cosmos_framework/data/generator/local_datasets/sft_dataset.py)。
- LeRobot v3 视频训练：[`LeRobotSFTDataset:516`](../../cosmos_framework/data/generator/local_datasets/sft_dataset_lerobot3.py#L516)。
- 视频解码、抽帧、caption、裁剪和序列计划：`data/generator/augmentors/`。
- 模态序列与位置组织：`data/generator/sequence_packing/`。

LeRobot 视频路径支持发现数据集、读取 metadata、分辨率档位、FPS 限制和长视频策略。`long_video_policy="split"` 在 metadata 层生成窗口，不需要重写原始视频；overlap 增加了重复观测，也会改变长 episode 的采样权重。

这条纯视频数据链与下面的因果动作 Reader 链用途不同。相同 LeRobot 文件结构不代表相同训练语义。参见[数据说明](../dataset_jsonl.md)、[LeRobot 实现](../../cosmos_framework/data/generator/local_datasets/sft_dataset_lerobot3.py)。

## 7. 因果动作数据链：后续开发最需要理解的部分

### 7.1 从来源声明到 batch

```mermaid
flowchart TD
    A[Sources JSON] --> B[数据根目录发现]
    B --> C[AgiBot / EgoSuite Reader]
    C --> D[SegmentPlanner: 完整时间片段]
    D --> E[BlockState: anchor 与模板编码]
    E --> F[独立 state/action 统计归一化]
    F --> G[Transform 与 SequencePlan]
    G --> H[CausalActionDatasetGroup]
    H --> I[CausalActionMixture: 来源权重与分片]
    I --> J[RankPartitionedDataLoader / PackingDataLoader]
    J --> K[OmniMoTCausalActionModel]
```

总装配位于 [`causal_action_factory.py`](../../cosmos_framework/data/generator/action/datasets/causal_action_factory.py)。当前 `READERS` 注册的因果来源是 `agibot` 与 `egosuite`；目录中其他历史机器人 Reader 不等于已经接入这条工厂链。

工厂当前以固定 `Pool(8)` 初始化 Reader，并按统计文件路径共享 `BlockStatistics` 对象。`table_backend="parquet"` 走直接 Parquet 窗口读取，`hf` 保留另一读取路径；`early_video_sampling` 控制能否提前减少视频物化量。这些配置首先影响 CPU 内存与数据吞吐，不改变模板的字段语义。

### 7.2 Reader 负责读取，不负责替模型决定物理语义

[`ActionReadOptions`](../../cosmos_framework/data/generator/action/sample_contract.py) 定义：

- 从哪个字段读 state / action；
- state/action 各自使用哪个数据集级有效性 mask；
- action 目标是现成 action 列，还是 state 列；
- 相对于对齐网格的时间偏移。

例如当前 [`sources/agibot.json`](../../examples/action_pretrain/sources/agibot.json) 设置 `action_from_state=true` 和 `action_time_offset_steps=1`，含义是取**下一步实测 state 作为目标**。这一步还不是做差分；随后模板才决定相对 anchor 编码。

缺少目标时应拒绝该片段，不能用末帧重复或零填充制造目标。字段名、时间偏移和 mask 都属于数据契约，修改后需要重新验证统计与训练样本。

### 7.3 55 维模板的含义

当前动作配方选择 [`ActionStateTemplate55`](../../cosmos_framework/data/generator/action/action_state_template.py)，版本标识为 `unified55-xyzw-absolute-gripper-hand-v4`。模板独立于磁盘读取和统计文件，负责通道布局、有效性检查及目标编解码。

| 维度区间，左闭右开        | 含义                            |
| ------------------------- | ------------------------------- |
| `0:7`、`7:14`             | 左/右机械臂关节                 |
| `14:21`、`21:28`          | 左/右 EEF：位置与 `xyzw` 四元数 |
| `28:29`、`29:30`          | 左/右夹爪                       |
| `30:36`、`36:42`          | 左/右灵巧手                     |
| `42:46`、`46:48`、`48:51` | 腰、头、移动底盘                |
| `51:55`                   | 保留通道，必须无效              |

相对标量使用 `target - block_anchor`；EEF 旋转使用 `inverse(anchor) * target`；夹爪与灵巧手保持绝对目标。解码时反向处理，四元数做单位化和确定性符号规范。**不能把全部 55 维统一作普通数值差分，也不能把旋转写成四元数逐元素减法。**

mask 是 `[55]` 的数据集级有效向量，True 表示真实有效。state 和 action 的有效性独立；需要相对编码的动作维必须有有效 state anchor，绝对夹爪/手目标则不要求对应 state 维存在。无效维清零，有效维的非有限值被拒绝。

### 7.4 时间几何：32 个 action 不等于 32 个 latent

![图 2：两个动作块与观测、抽帧视频及 VAE latent 的时间对齐](figures/action-temporal-alignment.png)

*图 2：`o` 表示原始对齐网格上的观测索引。第二块从 `a32` 开始，anchor 使用边界观测 `state(o32)`；不是 `state(o33)`。该示例限定视频 stride 和 VAE 时间压缩倍率均为 4。*

[`CausalBlockGeometry`](../../cosmos_framework/data/generator/action/causal_block_geometry.py) 统一决定切片、抽帧和 action→latent 映射。以当前动作模板参数为例：

```text
actions_per_block = 32
video_stride = 4
VAE temporal_compression_factor = 4

一个预测 latent 对应动作步数 = 4 × 4 = 16
一个动作 block 对应预测 latent 数 = 32 / 16 = 2
N 个 block：action = 32N，observation = 32N + 1
抽帧后视频帧数 = 8N + 1，VAE latent 数 = 2N + 1
```

例如 N=3：96 个动作目标、97 个对齐观测、25 个视频帧、7 个 latent。第一个 latent `L0` 是独立视觉条件，不对应伪造的 action；真实 action 映射从 `L1` 开始。

这里的 55 是通道宽度，32 是时间步数，2 是预测 latent 数，不能互换。VAE 压缩倍率也不是普适常数：当前动作工厂按 4 构造，换 VAE 时必须同步修改并验证相关契约。

视频抽帧后 FPS 降低，action FPS 保持对齐后的动作频率。mRoPE 使用各自的时间语义；不要既下采样 FPS 又重复除以 VAE 压缩倍率。

### 7.5 Anchor、统计和混合采样

[`build_block_sample:138`](../../cosmos_framework/data/generator/action/block_state.py#L138) 对每个 block 取起点实测 state 作为 anchor；先按模板编码 target，再分别归一化 state 和 action。metadata 保留原始 anchors、mask、映射、模板和统计对象，推理才能恢复物理目标。

统计工具位于 [`compute_causal_action_stats.py`](../../tools/compute_causal_action_stats.py)、[`compute_causal_action_stats_parallel.py`](../../tools/compute_causal_action_stats_parallel.py) 和 [`aggregate_causal_action_stats.py`](../../tools/aggregate_causal_action_stats.py)。生产训练配方默认不允许 mock statistics。换来源、mask、目标时间偏移、模板或编码策略后，应重新检查统计是否仍适用。

[`CausalActionMixture`](../../cosmos_framework/data/generator/action/datasets/causal_action_mixture.py) 在 packing **之前**做来源级加权采样，各来源保留独立 Reader 和统计；同一 rank 的 packed batch 可以混入不同来源。`weight` 是来源抽样权重，不是单个 episode 的损失权重。

分片覆盖 rank 与 worker，当前要求每个来源至少有足够片段供全部 shard 分配。小数据源报错时先降低 worker/rank 数，不要随意复制样本绕过校验。

## 8. 因果训练：双流、可见性与 grouped TND

![图 3：纯视频 teacher forcing 的可见性与 GenKVCache 推理提交过程](figures/causal-training-inference.png)

*图 3：左侧展示历史窗口足以包含 C0/C1 时，当前 noisy 块 N2 的允许与禁止读取关系；UND text 是独立上下文，不属于 clean 视频流。右侧强调去噪期间缓存只读，完成后重新执行 clean prefill 才提交 KV。此图仅说明纯视频路径，不代表动作 Session 的执行反馈逻辑。*

### 8.1 三类 mask 必须分清

| 类型                       | 含义                         | 典型约定                                                              |
| -------------------------- | ---------------------------- | --------------------------------------------------------------------- |
| state/action validity mask | 哪些物理通道有真实含义       | True = 有效                                                           |
| condition mask             | 哪些位置已知、不需要去噪预测 | 1 = 条件，0 = 生成                                                    |
| attention mask             | 某 query 能读取哪些 key      | 后端 `blocked_mask` 的 True = 禁止；部分参考构造函数返回 visible=True |

这些 mask 的形状、极性和用途不同。尤其 [`dense_action_mask`](../../cosmos_framework/data/generator/sequence_packing/causal_action.py) 返回的是可见关系，不能不经极性转换直接作为 NPU 的 blocked mask。

### 8.2 纯视频 teacher forcing

训练同时构造 clean 与 noisy 视觉流。对 block i：

- clean query 读取允许的更早 clean block 和当前 clean block；
- noisy query 读取允许的更早 clean block 和当前 noisy block；
- 不允许 noisy 当前块读取同一块的 clean 答案；
- 不允许跨样本访问，也不允许读取未来 block。

这使网络能学习“根据真实历史去噪当前块”，同时通过 mask 防止抄答案。源码分为[几何与布局](../../cosmos_framework/data/generator/sequence_packing/teacher_forcing.py)、[模型侧扩展与校验](../../cosmos_framework/model/generator/causal_teacher_forcing.py)、[Attention 调用](../../cosmos_framework/model/generator/mot/teacher_forcing_attention.py)。

**以当前代码为准的两个细节：**

1. `sample_teacher_forcing_geometry` 为 packed batch 内每个样本独立采样 block size 和 history window；不是整个 batch 永远共享一对 S/K。
2. `build_teacher_forcing_frame_block_ids` 将首个 latent 设为 singleton block，其余 latent 再按 block size 分组。旧实现说明中“首帧不特殊处理”的叙述不能直接用于当前版本。

当前视频预训练配方范围为 S=1～4、history=1～64，但这是特定 TOML 的配置，不是全库固定值。训练验证器目前只允许 T2V 空视觉条件，拒绝 I2V/V2V 训练；I2V 的存在来自另一条推理路径。参见 [`validate_teacher_forcing_conditioning:111`](../../cosmos_framework/model/generator/causal_teacher_forcing.py#L111)。

### 8.3 为什么需要 TND

`teacher_forcing_dense_mode` 有 `global`、`per_sample`、`grouped_tnd`。前两者适合作为显式 mask 的参照；长序列会遇到二维 token-pair mask 的内存和计算成本。

[`build_tnd_plan`](../../cosmos_framework/model/generator/mot/teacher_forcing_tnd.py) 把相同可见集合的 query 组成组，gather 对应的 UND、历史 clean 和当前块 KV，交给无显式二维 mask 的变长 Attention。TND 表示 token/head/dimension 布局，不是新的训练目标。

它需要保持与 dense 版本相同的数学可见性。多个 query 组会重复使用历史 KV，反向时必须把梯度正确累加回原 token；实现使用 FP32 累加等处理，并在 NPU 自定义反向中按 chunk 重物化 gathered 数据。

`teacher_forcing_tnd_max_kv_tokens` 限制每次分块调用的 gathered KV 预算，**不等于整个训练过程的显存上限**。原始 token、输出、保存的统计与梯度检查点仍占内存。NPU TND 后端还有单次 token 数和序列数限制，常量定义在 [`npu_fusion_attention/functions.py`](../../cosmos_framework/model/attention/npu_fusion_attention/functions.py)。

仓库中的 [TND/BSA 实验报告](../causal_teacher_forcing_tnd_bsa_experiment_summary_zh.md) 记录过优化收益，但当前 schema 允许的三种模式中没有 `bsa`。不要把历史实验报告中的后端名称直接填进当前 TOML。

## 9. 因果动作训练与纯视频路径的差异

### 9.1 三种任务

| 模式               | 已知条件                                    | 主要生成目标         |
| ------------------ | ------------------------------------------- | -------------------- |
| `forward_dynamics` | 文本、视觉初始/历史、当前动作条件、实测状态 | 当前块视觉变化       |
| `inverse_dynamics` | 文本、当前视觉条件、历史、实测状态          | 当前块动作           |
| `policy`           | 文本、初始/历史视觉、实测状态               | 当前块动作及未来视觉 |

`joint` 是训练时按权重抽样这三种模式，不是第四种物理任务。默认三者等权，可由来源的 `joint_mode_weights` 调整。条件索引由 [`transforms.py`](../../cosmos_framework/data/generator/action/transforms.py) 和 [`CausalActionSFTDataset`](../../cosmos_framework/data/generator/action/datasets/causal_action_sft_dataset.py) 共同确定。

### 9.2 当前状态与历史分离

动作序列布局增加了四种 stream：clean 视觉历史、当前生成目标、当前条件、每块不可变实测 state。历史只保留视觉，**不把历史 action/state 当作持续累积的记忆**。

clean 历史不能吸收当前 action/state 信息，否则经过多层网络后仍会发生间接泄漏。state token 只读取 UND 和自身，当前块的生成 query 才按规则读取对应 state。源码依据：[`causal_action.py`](../../cosmos_framework/data/generator/sequence_packing/causal_action.py) 与 [`causal_action_tnd.py`](../../cosmos_framework/model/generator/mot/causal_action_tnd.py)。

### 9.3 噪声与 loss

动作和视频使用对齐到 block 的共享 timestep；当前因果动作子类拒绝独立 action schedule。它把有效性 mask 合入条件/loss 逻辑，避免保留位和无效通道产生监督，并按 active 元素归一化。

当前 [`action_midtrain_edge_causal_tnd.toml`](../../examples/action_pretrain/action_midtrain_edge_causal_tnd.toml) 使用 BF16、FSDP、完整 activation checkpointing，关闭 compile 和 EMA。优化器只选择列出的生成与动作/状态接口参数；这不是默认把整网所有参数全部更新。

warm-start 时跳过新动作/状态接口与 EMA 权重；同一实验的正常 DCP resume 则是另一种恢复语义。不要把“从视频 backbone 初始化动作训练”与“完整恢复中断训练”混为一谈。

## 10. 推理架构与因果视频 KV Cache

### 10.1 通用批推理链路

```text
scripts/inference.py
  → 解析 setup 与输入 JSON overrides
  → 加载模态默认值并校验请求
  → OmniInference.create()
  → Cosmos3OmniConfig / Cosmos3OmniModel 加载配置与权重
  → 构造 batch / SequencePlan
  → OmniMoTModel.generate_samples_from_batch()
  → sampler 多步调用 denoise()
  → VAE 解码 / 动作解码 / 文本输出
  → sample_args.json、sample_outputs.json、媒体与日志
```

关键文件：[推理入口](../../cosmos_framework/scripts/inference.py)、[`OmniInference:1131`](../../cosmos_framework/inference/inference.py#L1131)、[`Cosmos3OmniModel:489`](../../cosmos_framework/inference/model.py#L489)、[`generate_samples_from_batch:2614`](../../cosmos_framework/model/generator/omni_mot_model.py#L2614)。

采样默认值位于 `inference/defaults/<mode>/sample_args.json`，参数模型在 `inference/args.py`。增加推理参数通常需要一起检查 schema、override 合并、默认值、模型调用和输出记录。

### 10.2 因果视频推理怎样运行

可先对照[图 3 右半部分](figures/causal-training-inference.png)，再沿下面的步骤阅读实现。

[`OmniMoTCausalModel`](../../cosmos_framework/model/generator/omni_mot_causal_model.py) 的推理过程：

1. 验证 Text+Image、单样本、视觉条件为 `[0]` 等约束。
2. 用首帧 latent 做 prefill，建立理解侧和初始 clean KV。
3. 为当前生成块建立噪声与位置模板。
4. 每个 diffusion step 只读历史缓存，计算当前块速度并更新噪声。
5. 当前块去噪完成后，以 clean 表示再次 prefill，校验并 commit KV。
6. 按历史窗口淘汰旧块，再生成下一块；最终拼接 latent 并解码。

**不能把最后一次 noisy forward 的 KV 直接当成 clean 历史。** 这也是为什么代码区分 READONLY 和 APPEND，并且先暂存所有层再提交。CFG 开启时 conditional/unconditional 各有缓存，提交前一起校验，避免状态不一致。参见 [`GenKVCache:70`](../../cosmos_framework/model/generator/mot/gen_kv_cache.py#L70)。

当 `guidance=1.0` 时不创建 unconditional 分支。当前视频因果请求限制 history 最大为 `min(16, 训练配置上限)`，且不支持 CP/CFGP；FSDP 分片 rank 必须接收一致请求。这些是代码限制，不应通过仅调整启动卡数绕过。

长度关系在当前 Wan causal VAE 下为：

```text
latent_frames = 1 + num_blocks * block_size
pixel_frames  = 1 + 4 * num_blocks * block_size
```

例如 16 块、每块 2 latent 对应 129 个像素帧。实际长度校验仍以活动 tokenizer 的 `get_pixel_num_frames()` 为准。用 `causal_num_blocks` 配置长度时，不要同时沿用普通推理的 `num_frames`。

可读示例：[运行说明](../causal_gen_kv_cache_inference.md)、[逐层代码导读](../causal_gen_kv_cache_code_guide.md)、[启动脚本](../../examples/run_causal_gen_kv_cache_bridge_val.sh)。其中具体 checkpoint、数据集和 conda 环境路径属于已有实验，迁移机器时必须检查。

## 11. 动作推理与执行闭环

[`CausalActionSession:14`](../../cosmos_framework/inference/causal_action/session.py#L14) 是一个较明确的集成边界：

```text
读取当前真实 state + image
  → generate_current_block()
  → 输出一个完整的绝对物理动作块
  → 外部控制器执行
  → commit_execution_feedback(observation, executed_steps)
  → 保存实际视觉反馈，增加 revision
  → 再次读取新的 state + image
```

它要求调用方提供 planner 或 batch_builder，后者必须保留当前实测状态及其有效性。存在 pending 动作块时不能再次规划；当前只接受整个块已执行的反馈，不支持半块执行后的局部重规划。

Session 的历史是实际观测，不应该用模型生成视频冒充执行反馈。新的规划调用还应清理请求级缓存，防止旧状态穿透到新请求。

模型输出转为机器人目标由 [`real_actions`](../../cosmos_framework/inference/causal_action/outputs.py) 完成：筛选生成动作、反归一化、找回原始 block anchor、模板解码。执行适配器按显式槽位 mask 取维度，不能直接切前 `raw_action_dim` 个通道。

仓库还有 DROID、LIBERO、RoboLab 策略服务入口和 `simulation/libero/`。它们展示不同对接方式，但不能直接推断某一服务协议已经接入全部新模板与 Session 行为。接真实机器人时，单位、坐标系、频率、控制模式和执行约束仍由外部适配层确认。

## 12. 分布式训练、Checkpoint 与观测

### 12.1 并行机制

- DDP：Trainer 使用 DDP wrapper。
- FSDP：模型构建阶段安排参数分片和混合精度；Trainer 使用已完成包装的模型。
- CP / CFGP：通用模型包含相关机制，但因果 teacher-forcing 和 GenKVCache 有明确限制，不能按通用能力表推断可用。
- activation checkpointing：以重计算换激活内存；与 DCP 磁盘 checkpoint 是不同概念。
- compile：是可选图编译策略，NPU 示例通常先关闭以便验证。

相关实现位于 [`parallelize_unified_mot.py`](../../cosmos_framework/model/generator/mot/parallelize_unified_mot.py)、[`parallelize_vfm_network.py`](../../cosmos_framework/model/generator/mot/parallelize_vfm_network.py) 和 [`utils/generator/parallelism.py`](../../cosmos_framework/utils/generator/parallelism.py)。

### 12.2 权重与训练状态

[`DistributedCheckpointer:667`](../../cosmos_framework/checkpoint/dcp.py#L667) 管理模型与训练状态恢复，含自定义 load/save planner、分布式读写和异步保存相关逻辑。数据加载状态通过对应 callback 与 checkpoint 机制衔接。

开发时区分：

1. **基础模型初始化**：从预训练权重加载选定参数，允许新接口初始化。
2. **完整 resume**：恢复该次训练的 iteration、优化器、scheduler 等状态及可用数据位置。
3. **推理加载 / HF 导出**：关注可推理的模型配置、权重映射和 tokenizer/processor 资产，不等于完整训练状态。

转换入口：[`convert_model_to_dcp.py`](../../cosmos_framework/scripts/convert_model_to_dcp.py)、[`export_model.py`](../../cosmos_framework/scripts/export_model.py)、[`convert_model_to_diffusers.py`](../../cosmos_framework/scripts/convert_model_to_diffusers.py)。导出共享层不意味着其他框架能自动重现定制 causal attention、state metadata 和 cache 协议。

### 12.3 日志和回调看哪里

`callbacks/` 中的数据状态、梯度裁剪、loss/采样可视化、memory trace、tokens/sec 与 W&B 回调是观察训练的主要入口。新增周期性统计优先考虑 callback，避免继续扩大核心训练循环。

输出路径由实验身份与 `IMAGINAIRE_OUTPUT_ROOT` 等配置决定；TOML 的 `project/group/name` 会影响 run 目录。恢复实验前必须确认配置、模型规模、模板、统计和加载状态语义一致，而不是只复用同名目录。

## 13. Ascend 适配：不只是安装 torch_npu

### 13.1 四个实际适配层

1. **兼容重定向**：训练入口尝试导入 `torch_npu.contrib.transfer_to_npu`；不少原实现仍包含 `.cuda()`、`device="cuda"` 和 CUDA GradScaler 写法。
2. **真实后端选择**：[`device_backend.py`](../../cosmos_framework/utils/device_backend.py) 按 NPU/CUDA/CPU 可用性选择设备，分别使用 HCCL/NCCL/Gloo，并为 DeviceMesh 提供真实设备类型。
3. **框架设备标志**：[`flags.py:59`](../../cosmos_framework/utils/flags.py#L59) 在导入时读取 `COSMOS_DEVICE`；NPU 启动脚本明确设置 `COSMOS_DEVICE=npu`，不能只依赖兼容重定向。
4. **算子级实现**：Attention 使用 `npu_fusion_attention`，Nemotron 的 RoPE/RMSNorm 使用 NPU 融合算子，teacher forcing 有 grouped TND 前后向实现。

因此 `COSMOS_DEVICE`、兼容层与自动探测后端不是同一个开关。修改设备代码时，要分别确认张量分配、DeviceMesh、通信后端和 tokenizer 所用设备。

### 13.2 当前移植边界

- [`scripts/inference.py`](../../cosmos_framework/scripts/inference.py) 顶层直接导入 `torch_npu`；Nemotron 实现也有顶层导入。部分底层后端的导入是 lazy 的，但这不足以保证所有入口都能在纯 CUDA/CPU 环境启动。
- `.python-version` 为 3.13，项目 metadata 的最低 Python 要求与 Ruff target 是另外的约束；不能把它们当成一个统一安装版本。
- `pyproject.toml`、Docker 和 `justfile` 仍含大量 CUDA 依赖组；`just install` 不是已验证的 Ascend 环境安装流程。
- Ascend 环境需要匹配驱动、CANN、PyTorch 与 torch_npu，并验证 BF16、Attention 和分布式算子组合。
- 某些 dryrun 仍会导入模型或设备相关模块，不代表无需 NPU runtime。

### 13.3 性能分析顺序

建议先查数据等待、长样本几何和各 rank 的慢尾，再查 Attention/FFN、Host 同步与通信。避免仅按 token 总量判断 attention 成本，也不要把设备异步执行的等待全部归因到最后出现的某个拷贝算子。

[Ascend 性能报告](../ascend_npu_profiling_zh.md) 记录过 Host 同步消除、RoPE/RMSNorm 融合、GQA 和长视频切片实验。其收益依赖数据、卡数和序列几何；本文不把历史数字当成这台服务器上的复测结果。

## 14. 测试、CI 与推荐验证方式

### 14.1 当前测试布局

pytest 配置在 [`.pytest.toml`](../../.pytest.toml)，公共 fixture 和硬件筛选在 [`conftest.py`](../../conftest.py)。文件命名为 `*_test.py`，大量测试与实现同目录；`level(l)`、`gpus(n)`、`manual` 控制不同层级和执行条件。

建议按改动边界选择测试：

| 修改范围             | 优先检查的测试文件                                                                                 |
| -------------------- | -------------------------------------------------------------------------------------------------- |
| 模板、状态与动作编码 | `action/block_state_test.py`、`action/pose_utils_test.py`                                          |
| 时间几何与片段       | `action/causal_block_geometry_test.py`、`action/segment_planner_test.py`                           |
| Reader 与混合来源    | `action/datasets/segment_lerobot_dataset_test.py`、`action/datasets/causal_action_mixture_test.py` |
| 视觉双流布局与 mask  | `sequence_packing/teacher_forcing_test.py`、`mot/teacher_forcing_attention_test.py`                |
| 因果动作位置与网络   | `sequence_packing/causal_action_position_test.py`、`mot/causal_action_template_test.py`            |
| KV Cache 与采样      | `mot/gen_kv_cache_test.py`、`generator/causal_inference_test.py`                                   |
| 执行闭环             | `inference/causal_action/session_test.py`                                                          |
| 通用 DataLoader      | `dataflow/golden_vfm_test.py`、`dataflow/resume_test.py`                                           |

表中短路径相对于相关 `cosmos_framework/data/generator/`、`model/generator/` 或主包目录，实际文件应按名称定位。没有配置统一的最低覆盖率百分比。

### 14.2 建议执行顺序

以下是建议的验证命令。本次只执行了第一条 `PRINT_ONLY` 检查；其余需在匹配依赖/硬件环境中执行：

```bash
# 无模型执行的启动参数检查
PRINT_ONLY=1 bash examples/action_pretrain/launch_midtrain_action_causal.sh

# 在已配置的 Ascend 环境中解析并输出训练配置
DRY_RUN=1 NPROC_PER_NODE=1 \
  bash examples/action_pretrain/launch_midtrain_action_causal.sh

# 选择与改动相关的测试，避免一开始启动整个多卡套件
python -m pytest cosmos_framework/data/generator/action/causal_block_geometry_test.py -q
python -m pytest cosmos_framework/model/generator/mot/gen_kv_cache_test.py -q

# 在来源路径、统计和 checkpoint 已配置后运行短训练
NPROC_PER_NODE=1 \
  bash examples/action_pretrain/launch_midtrain_action_causal.sh trainer.max_iter=3
```

上面的训练会实际读数据、分配设备和保存 run/checkpoint；先修改脚本依赖的环境变量和实验身份。三步 smoke 至少确认 loss 有限、backward/optimizer 完成、状态/动作形状正确，再逐项增加数据长度、多卡、checkpointing 和 compile。

CI 文件 [`.github/workflows/gpu-tests.yml`](../../.github/workflows/gpu-tests.yml) 当前保留名称，但只复用 pre-commit 工作流，注释说明缺少匹配的自托管 H200 runner。**CI 通过不等于运行过 GPU/NPU 训练测试。** `just test` 的硬件发现也仍使用 `nvidia-smi`，不能不加检查地用于 NPU。

## 15. 后续开发应该改哪里

| 开发目标                     | 建议入口                                                 | 需要同时维护的契约                           |
| ---------------------------- | -------------------------------------------------------- | -------------------------------------------- |
| 调学习率、训练步数、数据预算 | 对应 TOML                                                | 基础实验继承值、CLI 覆盖、实际可训练参数     |
| 新增 TOML 参数               | `configs/toml_config/`、对应 defaults                    | schema、映射、默认值与实验注册               |
| 接入新机器人来源             | 新 Reader、`causal_action_factory.READERS`、Sources JSON | 对齐时间、字段、视角、mask、统计、完整片段   |
| 修改动作通道布局             | `action_state_template.py` 或新模板类                    | 模板版本、投影宽度、统计与导出/执行适配      |
| 修改预测块长度               | `CausalBlockGeometry` 与配方                             | action/视频/VAE/mRoPE/anchor/cache 几何      |
| 修改 causal 可见性           | `sequence_packing/`、`mot/*tnd.py`                       | dense 参考与 TND 输出、梯度、泄漏防护        |
| 增加 NPU Attention 路径      | `model/attention/`                                       | shape、dtype、GQA、mask 极性、反向与限制检查 |
| 新增训练统计或可视化         | `callbacks/`                                             | 生命周期、分布式归约、额外同步成本           |
| 修改采样策略                 | `diffusion/samplers/`、推理参数                          | timestep 方向、条件保持、CFG 与 cache 提交   |
| 对接机器人控制端             | `inference/causal_action/` 与独立执行适配器              | 真实 state、单位、槽位、完整执行反馈         |
| 调整导出或恢复               | `checkpoint/`、`scripts/export_model.py`                 | key 映射、EMA、训练状态与新接口初始化        |

### 接入新机器人来源的最短可审查交付

1. 提供一个完整小片段及字段/单位/时间轴说明。
2. Reader 输出 T 个目标与 T+1 个观测，并携带独立 state/action mask。
3. 用模板证明 encode→decode 可以还原有效物理字段。
4. 用实际读取与 block 编码策略生成统计，禁止默认落到 mock。
5. 在工厂注册并加入 Sources JSON，确认来源权重和 rank/worker 分片。
6. 用同一条样本核验视频、action_frame_ids、anchor 与 block 边界。
7. 完成相关单测及单卡短训练，再考虑多来源、多卡和性能。

## 16. 已观察到的边界与开发风险

这些是静态阅读能确认的约束或需要验证的风险，不是本次运行已触发的故障清单。

1. **文档演进与代码不完全同步**：旧 teacher-forcing 文档对 batch 共享几何和首帧处理的描述已不同于当前实现；部分目录指南列的是规划模块。修改前从实际 recipe→experiment→class 追踪。
2. **设备兼容层不是全库可移植性证明**：既有自动 backend 层，也有硬编码 CUDA 和顶层 NPU 导入。新增功能应明确其可运行设备和导入路径。
3. **来源异常可能被跳过**：`CausalActionSFTDataset` 区分原始读取错误，但外层 `CausalActionMixture._source_stream` 当前捕获除内存错误外的广泛 `Exception` 并记录后继续。这会让统计、变换等错误也表现为跳样；应监控错误率和来源实际产出，必要时增加有界失败或 fail-fast 策略。
4. **多来源窗口与 overlap 改变分布**：来源级 weight、片段数量、长 episode 拆分与重叠共同决定有效采样分布，不能只看原始 episode 数。
5. **统计属于训练契约**：相同 55 维 shape 不代表同单位、坐标系、目标定义和 mask。跨任务复用统计前先核对模板与编码。
6. **TND 的预算不是整网显存预算**：需要一起考虑 VAE、UND/GEN 长度、gather 重复、梯度累积、FSDP 与 activation checkpointing。
7. **服务包装与定制模型可能不等价**：导出到通用生态前，要核对 state 投影、因果 mask、动作 metadata 和 cache 是否都被消费。
8. **测试与历史报告不能替代设备验证**：当前 CI 不运行实际 GPU/NPU 训练；已有报告中的吞吐值不能直接移植到不同卡型和 recipe。
9. **内置 LeRobot 会影响导入来源判断**：仓库包含本地 `lerobot/`，其 `__version__` 又读取已安装发行包 metadata；版本字符串本身不足以证明正在执行哪份实现。排查时一起检查 `lerobot.__file__`。

## 17. 建议的代码阅读与开发顺序

### 第一轮：走通静态调用链

先读一个实际 TOML 和配套 launcher，再读 `load_experiment_from_toml`、对应实验注册、Trainer 和模型 `training_step`。输出自己的“参数→对象→函数”小图；不要从庞大的 `unified_mot.py` 第一行开始逐行通读。

### 第二轮：固定一条数据核对语义

依次检查 Reader、geometry、模板、统计、SequencePlan 和 condition mask，记录每步张量 shape、FPS、单位、anchor 和 action 时间索引。目标是能手算一个 32-action block 的全部对应关系。

### 第三轮：从 dense 参考理解优化实现

先理解一小段视频/动作的可见性，再对照 grouped TND 的 query/KV 分组和反向累加。修改优化后端时，同时比较输出与梯度，不能只看 loss 能否下降。

### 第四轮：连接训练与真实使用

用同模板、同统计、同动作槽位验证输出反归一化和相对目标解码，再连接 `CausalActionSession`。推理先固定短序列、少步采样和关闭 compile，最后增加完整执行反馈、多卡或在线服务。

### 继续深入的现有文档

- [安装与依赖](../setup.md)、[训练说明](../training.md)、[推理说明](../inference.md)。
- [Edge SFT 代码导读](../cosmos3_edge_sft_code_walkthrough_zh.md)、[DataLoader 重构说明](../cosmos3_sft_dataloader_reconstruct_liujin.md)。
- [因果训练早期实现说明](../omni_mot_causal_training_implementation_zh.md)：用于理解设计背景，具体行为按当前代码核对。
- [KV Cache 代码导读](../causal_gen_kv_cache_code_guide.md)、[因果推理运行方式](../causal_gen_kv_cache_inference.md)。
- [DROID 策略服务](../action_policy_droid_server.md)、[DROID 动作后训练](../action_policy_droid_posttrain.md)。
- [Ascend 性能实验](../ascend_npu_profiling_zh.md)、[TND/BSA 对照实验](../causal_teacher_forcing_tnd_bsa_experiment_summary_zh.md)。

## 附：本文的验证范围

本文核对了 Git 基线、目录和 Python 文件计数、主入口及配置装配、核心模型调用链、因果数据契约、Attention 实现、KV Cache、设备适配和 CI 定义。保存时已检查 84 处相对文件引用及相关代码行号范围，并通过文档内 Bash 示例的语法检查。服务器未安装 `pre-commit`，因此未能执行仓库要求的 `rumdl-fmt` hook；表格已做对齐处理，但不将其等同于完整 lint 通过。

本次执行了动作 launcher 的 `PRINT_ONLY=1` 参数展开，确认入口、TOML 与 Sources JSON 的解析路径；输出仍含 `/path/to/...` 示例值，这不证明数据与模型已就绪。没有安装项目依赖、加载大型权重、运行训练/推理、执行机器人动作，也没有复测已有性能结论。后续开发应把代码静态约束、历史实验结果和本机运行证据分别记录。

### 配图来源

三张配图使用内置 Image Gen 生成，并按源码核对关键数量、箭头与术语；它们是辅助理解的逻辑示意，不替代正文中的实现约束。图片位于 `figures/`，完整生成与修订提示词见 [imagegen-prompts.json](figures/imagegen-prompts.json)。
