# 智能健身教练 Agent — 设计文档

**日期：** 2026-05-26  
**状态：** 待审阅  

---

## 1. 项目概述

构建一个基于 DeepSeek-Flash 大语言模型 + PyTorch 深度学习分类器的智能健身顾问 Agent。根据用户身体状况、目标和器械条件，自动生成个性化的安全训练计划。

动作数据来源：[free-exercise-db](https://github.com/yuhonas/free-exercise-db) — 开源（Unlicense）的 873 个动作数据集，包含每个动作的结构化特征（force、level、mechanic、equipment、肌肉群、类别）和双角度示范图片。

## 2. 核心架构：Scoring Gateway 模式

```
用户输入 → DeepSeek-Flash (生成候选动作) → PyTorch 分类器 (逐动作风险评分)
                                              ↓
                                         安全过滤器 (替换高风险动作)
                                              ↓
                                         最终训练计划
```

- **DeepSeek-Flash**：理解用户自然语言描述，生成候选训练动作列表
- **PyTorch 分类器**：对每个 `<用户, 动作>` 配对做风险评分，充当安全护栏
- **安全过滤器**：滤除高风险动作并替换为同类安全备选

## 3. 深度学习模块 — PyTorch 动作风险分类器

### 3.1 问题定义

三分类任务 —— 给定用户画像和动作特征，输出该动作对该用户的风险等级：
- **安全**：可直接采用
- **需注意**：调整强度/重量后可采纳
- **高风险**：禁止，必须替换

### 3.2 数据来源与构造

**动作特征 → 来自 free-exercise-db（873 个真实动作）**

free-exercise-db 提供的结构化字段直接映射为分类器输入特征：

| free-exercise-db 字段 | 分类器特征 | 编码方式 |
|------------------------|------------|----------|
| `force` | 发力类型 | push / pull / static → one-hot |
| `level` | 技术复杂度 | beginner / intermediate / expert → ordinal |
| `mechanic` | 动作类型 | isolation / compound → binary |
| `equipment` | 所需器械 | 13 种 → multi-hot |
| `primaryMuscles` | 主要肌群 | 17 种 → multi-hot |
| `secondaryMuscles` | 辅助肌群 | 17 种 → multi-hot |
| `category` | 动作类别 | 7 类 → one-hot |

**合成标签 → 运动科学规则引擎生成**

```
规则示例（基于 free-exercise-db 的真实字段编写）：
IF 用户.腰部损伤 == True  AND 动作.primaryMuscles 包含 "lower back" AND 动作.mechanic == "compound"  → 高风险
IF 用户.BMI > 30          AND 动作.category ∈ {plyometrics, cardio}   → 需注意
IF 用户.运动经验 > 2年    AND 动作.level == "expert"                  → 安全
IF 用户.膝关节损伤 == True AND 动作.primaryMuscles 包含 "quadriceps" AND 动作.mechanic == "compound" → 高风险
```

规则引擎遍历用户画像样本 × 873 个动作，自动标注风险标签，预计生成 ~10 万条训练样本。

### 3.3 模型架构：双塔 + 交叉注意力融合

```
       用户特征                          动作特征
  (年龄/体重/伤病史/            (动作名称/负重等级/
   运动频率/目标/器械)           目标肌群/关节参与/复杂度)
         │                              │
         ▼                              ▼
   ┌──────────┐                   ┌──────────┐
   │ User     │                   │ Action   │
   │ Encoder  │                   │ Encoder  │
   │ (MLP)    │                   │ (MLP)    │
   └────┬─────┘                   └────┬─────┘
        │                              │
        │  user_embed (d=128)          │  action_embed (d=128)
        └──────────┬───────────────────┘
                   │
                   ▼
           ┌──────────────┐
           │  融合层       │
           │  Concat +    │
           │  Cross Attn  │
           └──────┬───────┘
                  │
                  ▼
           ┌──────────────┐
           │  分类头       │
           │  Linear×3    │
           │  → Softmax   │
           │  3类输出      │
           └──────────────┘
```

- **User Encoder**：MLP 将用户画像编码为 d=128 向量
- **Action Encoder**：MLP 将动作特征编码为 d=128 向量
- **Fusion Layer**：拼接后通过交叉注意力层学习 `<用户, 动作>` 交互模式
- **Classification Head**：三层线性 + Softmax → 3 类概率分布

### 3.4 损失函数

```
总损失 = Focal Loss + λ × 有序正则项

1. Focal Loss (γ=2.0)：
   自动降低易分类样本的权重，聚焦难样本（高风险边界区域）

2. 有序正则项：
   三个类别有天然顺序（安全 < 需注意 < 高风险）
   序数距离惩罚矩阵：
       预测\真实  安全  注意  高风险
       安全        0    1     3
       需注意      1    0     1
       高风险      3    1     0
   惩罚跨越等级的错误，特别是"高风险→安全"的误判
```

### 3.5 训练配置

| 项目 | 选择 | 理由 |
|------|------|------|
| 优化器 | AdamW | 带权重衰减，适合小批量 |
| 学习率 | 1e-3, CosineAnnealing | 先快后慢，平滑收敛 |
| Batch size | 256 | 合成数据量大，充分利用 GPU |
| Epochs | 50-100, EarlyStopping(patience=10) | 防止过拟合 |
| 验证划分 | 0.8/0.1/0.1 分层 | 保证每类在验证集有代表 |
| 正则化 | Dropout(0.3) + BatchNorm | 泛化保障 |

### 3.6 评估指标

| 指标 | 目标 | 含义 |
|------|------|------|
| Recall@高风险 | > 0.90 | 高风险动作不能漏网 |
| Precision@高风险 | > 0.70 | 同时别错杀太多安全动作 |
| Macro F1 | > 0.80 | 三类平均表现 |
| 序数误差 MAE | < 0.3 | 错也错在相邻等级 |

## 4. LLM 模块

- **模型**：DeepSeek-Flash（远程 API 调用）
- **角色**：理解用户自然语言描述，生成结构化的候选训练动作列表
- **Prompt 设计**：
  - System Prompt：健身教练角色定义 + 动作生成约束 + 输出 JSON Schema
  - User Prompt：用户画像 + 训练目标 + 器械条件 + 偏好设置

## 5. 编排引擎

### 5.1 主流程

```
1. 用户输入 → 特征工程（UserProfile, ActionFeatures）
2. DeepSeek-Flash → 生成候选动作列表（JSON 结构化输出）
3. PyTorch 分类器 → 批量评分每个 <用户, 动作> 对
4. 安全过滤器 → 滤除 p(高风险) > 0.5 的动作 → 替换为安全备选
5. 组装最终训练计划 → 返回给用户
```

### 5.2 安全过滤器

- 阈值：p(高风险) > 0.5 即触发替换
- 替换策略：在 free-exercise-db 中按 `primaryMuscles` 分组，同肌群内选择风险分数最低且器械匹配的安全动作作为备选
- 无备选时：跳过该训练部位，标记在输出中

## 6. API 设计

### 6.1 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/v1/training-plan` | POST | 生成训练计划（主接口） |
| `/api/v1/risk-assessment` | POST | 仅风险评估（调试用） |
| `/api/v1/actions` | GET | 支持的动作列表 |
| `/api/v1/health` | GET | 服务健康检查 |

### 6.2 静态文件（动作图片）

```python
app.mount("/images", StaticFiles(directory="data/exercises"))
```

free-exercise-db 提供每个动作的双角度示范图（`0.jpg` / `1.jpg`），通过静态挂载直接暴露，API 响应中携带相对路径，前端可直接渲染。

### 请求示例

```json
POST /api/v1/training-plan
{
  "user": {
    "age": 35, "weight": 80, "height": 175,
    "injury_history": ["腰椎间盘突出"],
    "goal": "减脂增肌",
    "equipment": ["哑铃", "弹力带"],
    "experience_level": "beginner"
  },
  "preferences": {
    "duration_weeks": 4,
    "sessions_per_week": 3
  }
}
```

### 响应示例

```json
{
  "plan": {
    "weekly_schedule": [...],
    "risk_assessment": {
      "overall_risk": "safe",
      "action_scores": [
        {
          "action": "哑铃卧推",
          "risk": "safe",
          "probability": 0.92,
          "images": [
            "/images/Dumbbell_Bench_Press/0.jpg",
            "/images/Dumbbell_Bench_Press/1.jpg"
          ]
        }
      ],
      "replaced_actions": [
        {
          "original": "杠铃深蹲",
          "risk_level": "high",
          "reason": "脊柱负载 + 腰突风险",
          "replacement": "靠墙静蹲"
        }
      ]
    }
  }
}
```

## 7. 项目结构

```
fitness-coach/
├── src/
│   ├── classifier/            # PyTorch 深度学习模块
│   │   ├── data/
│   │   │   ├── rule_engine.py      # 规则引擎：合成标签生成
│   │   │   ├── dataset.py          # PyTorch Dataset 封装
│   │   │   └── exercise_loader.py  # 从 free-exercise-db 加载动作特征
│   │   ├── model/
│   │   │   ├── encoder.py          # User/Action Encoder (双塔)
│   │   │   ├── fusion.py           # 交叉注意力融合层
│   │   │   └── classifier.py       # 分类头 + 完整模型
│   │   ├── train.py                # 训练脚本
│   │   ├── evaluate.py             # 评估脚本
│   │   └── inference.py            # 推理接口
│   ├── llm/                   # LLM 调用模块
│   │   ├── deepseek_client.py
│   │   ├── prompt_templates.py
│   │   └── plan_parser.py
│   ├── orchestrator/          # 编排引擎
│   │   ├── pipeline.py
│   │   ├── safety_filter.py
│   │   └── action_registry.py  # 动作索引（加载 free-exercise-db 全量数据）
│   ├── api/                   # FastAPI 服务层
│   │   ├── main.py
│   │   ├── routes.py
│   │   ├── schemas.py
│   │   └── middleware.py
│   └── features/              # 特征工程
│       ├── user_profile.py
│       └── action_features.py
├── data/
│   └── exercises/              # free-exercise-db（873动作 JSON + 1746 图片）
├── tests/
├── config/
│   ├── model_config.yaml
│   └── app_config.yaml
├── scripts/
│   ├── generate_data.py
│   ├── train.sh
│   └── serve.sh
├── requirements.txt
└── README.md
```

## 8. 测试策略

| 层级 | 覆盖内容 | 工具 |
|------|----------|------|
| 单元测试 | 特征工程、数据解析、安全过滤、forward、损失函数 | pytest |
| 模型测试 | 训练收敛性、指标达标、导出一致性 | pytest + torch |
| 集成测试 | Pipeline 全链路（LLM Mock） | pytest + httpx |
| 已知案例 | 20 个经典场景（如：腰突+硬拉=高风险） | pytest |
| 安全测试 | 边界输入、异常输入 | pytest |

## 9. 落地路径

| 步骤 | 内容 | 产出 | 预估周期 |
|------|------|------|----------|
| 1. 数据准备 | 集成 free-exercise-db + 规则引擎合成标签 | 标注数据集 + 动作特征索引 | 2-3 天 |
| 2. 模型搭建 | 双塔编码器 + 融合层 + 损失函数 | 可 train 的模型代码 | 3-4 天 |
| 3. 模型训练 | 训练 + 评估 + TorchScript 导出 | .pt 权重 + 评估报告 | 2-3 天 |
| 4. API 骨架 | FastAPI + Schema + LLM Client Mock | 可启动的服务 | 2-3 天 |
| 5. 编排联调 | 完整 Pipeline + 真实 LLM 联调 | 端到端可运行 | 2-3 天 |
| 6. 测试覆盖 | 单元 + 集成 + 安全测试 | 测试套件 | 2-3 天 |

**总计预估：~3 周**（free-exercise-db 节省了手动构建动作模板库的时间）

## 10. 依赖

### Python

```
torch >= 2.0
fastapi >= 0.100
uvicorn
httpx
pydantic
openai  # DeepSeek 兼容 OpenAI SDK
pyyaml
scikit-learn
pytest
pytest-cov
```

### 外部数据

- [free-exercise-db](https://github.com/yuhonas/free-exercise-db) (Unlicense) — 873 个动作的 JSON 元数据 + 1,746 张示范图片，通过 `data/exercises/` 集成
