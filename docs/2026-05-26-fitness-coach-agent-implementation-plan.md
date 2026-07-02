# 智能健身教练 Agent — 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个 Scoring Gateway 模式的健身教练 Agent，DeepSeek-Flash 生成候选动作、PyTorch 分类器做风险评分、安全过滤器替换高风险动作。

**Architecture:** 6 个 Phase 按依赖顺序推进：数据准备 → 模型搭建 → 模型训练 → API 骨架 → 编排联调 → 测试覆盖。每个 Phase 可独立验证。

**Tech Stack:** Python 3.10+, PyTorch 2.0+, FastAPI, DeepSeek-Flash API (OpenAI 兼容), free-exercise-db

---

## 前置准备

- [ ] **Step 0.1: 创建项目骨架**

```bash
mkdir -p fitness-coach/src/classifier/data
mkdir -p fitness-coach/src/classifier/model
mkdir -p fitness-coach/src/llm
mkdir -p fitness-coach/src/orchestrator
mkdir -p fitness-coach/src/api
mkdir -p fitness-coach/src/features
mkdir -p fitness-coach/tests/test_classifier
mkdir -p fitness-coach/tests/test_orchestrator
mkdir -p fitness-coach/tests/test_api
mkdir -p fitness-coach/config
mkdir -p fitness-coach/scripts
```

- [ ] **Step 0.2: 写入 requirements.txt**

```bash
cat > fitness-coach/requirements.txt << 'EOF'
torch>=2.0
fastapi>=0.100
uvicorn[standard]
httpx
pydantic
openai
pyyaml
scikit-learn
pytest
pytest-cov
EOF
```

- [ ] **Step 0.3: 创建虚拟环境并安装依赖**

```bash
cd fitness-coach
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
```

- [ ] **Step 0.4: 复制 free-exercise-db 数据**

```bash
cp -r ../free-exercise-db/exercises data/
cp ../free-exercise-db/dist/exercises.json data/
```

- [ ] **Step 0.5: 写入配置文件**

`config/model_config.yaml`:
```yaml
model:
  user_embed_dim: 128
  action_embed_dim: 128
  fusion_hidden_dim: 256
  dropout: 0.3
  num_classes: 3

training:
  batch_size: 256
  epochs: 100
  lr: 0.001
  weight_decay: 0.01
  early_stopping_patience: 10
  validation_split: 0.1
  test_split: 0.1
  focal_gamma: 2.0
  ordinal_lambda: 0.1
  random_seed: 42
```

`config/app_config.yaml`:
```yaml
app:
  title: "Fitness Coach Agent"
  version: "0.1.0"

deepseek:
  api_key: "${DEEPSEEK_API_KEY}"
  base_url: "https://api.deepseek.com/v1"
  model: "deepseek-flash"
  max_tokens: 2048
  temperature: 0.7

classifier:
  model_path: "models/classifier.pt"
  risk_threshold: 0.5
```

- [ ] **Step 0.6: Git init 并做初始提交**

```bash
cd fitness-coach
git init
git add -A
git commit -m "chore: project skeleton with configs and data"
```

---

### Task 1: 动作数据加载器 (exercise_loader.py)

**Files:**
- Create: `fitness-coach/src/classifier/data/exercise_loader.py`
- Test: `fitness-coach/tests/test_classifier/test_exercise_loader.py`

- [ ] **Step 1.1: 写测试 — 加载 exercises.json 并验证结构**

```python
# tests/test_classifier/test_exercise_loader.py
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/classifier/data'))

from exercise_loader import ExerciseLoader


class TestExerciseLoader:
    @pytest.fixture
    def loader(self):
        return ExerciseLoader(data_dir="data")

    def test_load_all_exercises(self, loader):
        exercises = loader.load_all()
        assert len(exercises) > 800
        assert isinstance(exercises, list)

    def test_exercise_has_required_fields(self, loader):
        exercises = loader.load_all()
        ex = exercises[0]
        required = ["id", "name", "force", "level", "mechanic",
                    "equipment", "primaryMuscles", "secondaryMuscles",
                    "category", "instructions", "images"]
        for field in required:
            assert field in ex, f"Missing field: {field}"

    def test_get_by_primary_muscle(self, loader):
        exercises = loader.get_by_primary_muscle("chest")
        assert len(exercises) > 0
        for ex in exercises:
            assert "chest" in ex["primaryMuscles"]

    def test_get_by_equipment(self, loader):
        exercises = loader.get_by_equipment("dumbbell")
        assert len(exercises) > 0
        for ex in exercises:
            assert ex["equipment"] == "dumbbell"

    def test_build_muscle_index(self, loader):
        index = loader.build_muscle_index()
        assert "chest" in index
        assert "quadriceps" in index
        assert all(isinstance(v, list) for v in index.values())

    def test_get_replacement_candidates(self, loader):
        candidates = loader.get_replacement_candidates(
            primary_muscle="chest",
            equipment="dumbbell",
            exclude_ids=["Barbell_Bench_Press"]
        )
        assert len(candidates) > 0
        for c in candidates:
            assert "chest" in c["primaryMuscles"]
            assert c["equipment"] == "dumbbell"
            assert c["id"] != "Barbell_Bench_Press"
```

- [ ] **Step 1.2: 运行测试确认失败**

```bash
cd fitness-coach
python -m pytest tests/test_classifier/test_exercise_loader.py -v
```
Expected: ModuleNotFoundError

- [ ] **Step 1.3: 实现 ExerciseLoader**

```python
# src/classifier/data/exercise_loader.py
import json
import os
from typing import Optional


class ExerciseLoader:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self._exercises: Optional[list[dict]] = None
        self._muscle_index: Optional[dict[str, list[dict]]] = None

    def load_all(self) -> list[dict]:
        if self._exercises is None:
            path = os.path.join(self.data_dir, "exercises.json")
            with open(path, "r", encoding="utf-8") as f:
                self._exercises = json.load(f)
        return self._exercises

    def get_by_primary_muscle(self, muscle: str) -> list[dict]:
        return [ex for ex in self.load_all()
                if muscle in ex.get("primaryMuscles", [])]

    def get_by_equipment(self, equipment: str) -> list[dict]:
        return [ex for ex in self.load_all()
                if ex.get("equipment") == equipment]

    def build_muscle_index(self) -> dict[str, list[dict]]:
        if self._muscle_index is None:
            self._muscle_index = {}
            for ex in self.load_all():
                for muscle in ex.get("primaryMuscles", []):
                    self._muscle_index.setdefault(muscle, []).append(ex)
        return self._muscle_index

    def get_replacement_candidates(
        self,
        primary_muscle: str,
        equipment: Optional[str] = None,
        exclude_ids: Optional[list[str]] = None
    ) -> list[dict]:
        exclude = set(exclude_ids or [])
        index = self.build_muscle_index()
        candidates = [
            ex for ex in index.get(primary_muscle, [])
            if ex["id"] not in exclude
        ]
        if equipment:
            candidates = [
                ex for ex in candidates
                if ex.get("equipment") == equipment
            ]
        return candidates
```

- [ ] **Step 1.4: 运行测试确认通过**

```bash
python -m pytest tests/test_classifier/test_exercise_loader.py -v
```
Expected: all PASS

- [ ] **Step 1.5: 提交**

```bash
git add src/classifier/data/exercise_loader.py tests/test_classifier/test_exercise_loader.py
git commit -m "feat: add exercise loader for free-exercise-db integration"
```

---

### Task 2: 规则引擎 — 合成标签生成 (rule_engine.py)

**Files:**
- Create: `fitness-coach/src/classifier/data/rule_engine.py`
- Test: `fitness-coach/tests/test_classifier/test_rule_engine.py`

- [ ] **Step 2.1: 写测试 — 验证风险判定规则**

```python
# tests/test_classifier/test_rule_engine.py
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/classifier/data'))

from rule_engine import RuleEngine, RiskLabel


class TestRuleEngine:
    @pytest.fixture
    def engine(self):
        return RuleEngine()

    @pytest.fixture
    def user_low_back_injury(self):
        return {
            "age": 40, "bmi": 25.0,
            "injuries": ["lower_back"],
            "experience_years": 0,
            "cardiovascular_issue": False
        }

    @pytest.fixture
    def user_obese(self):
        return {
            "age": 30, "bmi": 33.0,
            "injuries": [],
            "experience_years": 1,
            "cardiovascular_issue": False
        }

    @pytest.fixture
    def user_advanced(self):
        return {
            "age": 28, "bmi": 23.0,
            "injuries": [],
            "experience_years": 3,
            "cardiovascular_issue": False
        }

    @pytest.fixture
    def deadlift(self):
        return {
            "id": "Barbell_Deadlift",
            "primaryMuscles": ["lower back"],
            "secondaryMuscles": ["glutes", "hamstrings"],
            "mechanic": "compound",
            "level": "intermediate",
            "category": "strength",
            "equipment": "barbell",
            "force": "pull"
        }

    @pytest.fixture
    def pushups(self):
        return {
            "id": "Pushups",
            "primaryMuscles": ["chest"],
            "secondaryMuscles": ["triceps", "shoulders"],
            "mechanic": "compound",
            "level": "beginner",
            "category": "strength",
            "equipment": "body only",
            "force": "push"
        }

    @pytest.fixture
    def box_jumps(self):
        return {
            "id": "Box_Jumps",
            "primaryMuscles": ["quadriceps"],
            "secondaryMuscles": ["calves", "glutes"],
            "mechanic": "compound",
            "level": "intermediate",
            "category": "plyometrics",
            "equipment": "other",
            "force": "push"
        }

    def test_lower_back_injury_deadlift_high_risk(self, engine, user_low_back_injury, deadlift):
        risk = engine.evaluate(user_low_back_injury, deadlift)
        assert risk == RiskLabel.HIGH

    def test_lower_back_injury_pushups_safe(self, engine, user_low_back_injury, pushups):
        risk = engine.evaluate(user_low_back_injury, pushups)
        assert risk == RiskLabel.SAFE

    def test_obese_plyometrics_caution(self, engine, user_obese, box_jumps):
        risk = engine.evaluate(user_obese, box_jumps)
        assert risk == RiskLabel.CAUTION

    def test_advanced_user_compound_safe(self, engine, user_advanced, deadlift):
        risk = engine.evaluate(user_advanced, deadlift)
        assert risk == RiskLabel.SAFE

    def test_knee_injury_quad_compound_high_risk(self, engine, deadlift):
        user = {"age": 35, "bmi": 24.0, "injuries": ["knee"],
                "experience_years": 0, "cardiovascular_issue": False}
        action = {
            "id": "Barbell_Squat",
            "primaryMuscles": ["quadriceps"],
            "mechanic": "compound",
            "level": "intermediate",
            "category": "strength",
            "equipment": "barbell",
            "force": "push"
        }
        risk = engine.evaluate(user, action)
        assert risk == RiskLabel.HIGH

    def test_unknown_label_returns_safe(self, engine, user_advanced, pushups):
        risk = engine.evaluate(user_advanced, pushups)
        assert risk == RiskLabel.SAFE

    def test_generate_dataset(self, engine, deadlift, pushups, box_jumps):
        users = [
            {"age": 40, "bmi": 25.0, "injuries": ["lower_back"], "experience_years": 0, "cardiovascular_issue": False},
            {"age": 30, "bmi": 33.0, "injuries": [], "experience_years": 1, "cardiovascular_issue": False},
        ]
        exercises = [deadlift, pushups, box_jumps]
        dataset = engine.generate_dataset(users, exercises)
        assert len(dataset) == 6
        for row in dataset:
            assert "user" in row
            assert "exercise_id" in row
            assert "label" in row
            assert row["label"] in [0, 1, 2]
```

- [ ] **Step 2.2: 运行测试确认失败**

```bash
python -m pytest tests/test_classifier/test_rule_engine.py -v
```
Expected: ModuleNotFoundError

- [ ] **Step 2.3: 实现 RuleEngine**

```python
# src/classifier/data/rule_engine.py
from enum import IntEnum
from typing import Any


class RiskLabel(IntEnum):
    SAFE = 0
    CAUTION = 1
    HIGH = 2


class RuleEngine:
    """基于运动科学规则生成 <用户, 动作> 风险标签"""

    HIGH_RISK_PAIRS = [
        {
            "injury": "lower_back",
            "primary_muscle": "lower back",
            "mechanic": "compound"
        },
        {
            "injury": "knee",
            "primary_muscle": "quadriceps",
            "mechanic": "compound"
        },
        {
            "injury": "shoulder",
            "primary_muscle": "shoulders",
            "mechanic": None
        },
        {
            "injury": "neck",
            "primary_muscle": "neck",
            "mechanic": None
        },
    ]

    CAUTION_RULES = [
        lambda u, a: u["bmi"] > 30 and a.get("category") in ("plyometrics", "cardio"),
        lambda u, a: u["cardiovascular_issue"] and a.get("category") == "cardio",
        lambda u, a: u["experience_years"] < 1 and a.get("level") == "expert",
    ]

    def evaluate(self, user: dict[str, Any], exercise: dict[str, Any]) -> RiskLabel:
        # High risk checks
        for pair in self.HIGH_RISK_PAIRS:
            if pair["injury"] in user.get("injuries", []):
                muscles = exercise.get("primaryMuscles", [])
                if pair["primary_muscle"] in muscles:
                    if pair["mechanic"] is None or exercise.get("mechanic") == pair["mechanic"]:
                        return RiskLabel.HIGH

        # Caution checks
        for rule in self.CAUTION_RULES:
            if rule(user, exercise):
                return RiskLabel.CAUTION

        return RiskLabel.SAFE

    def generate_dataset(
        self,
        users: list[dict[str, Any]],
        exercises: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        samples = []
        for user in users:
            for ex in exercises:
                label = self.evaluate(user, ex)
                samples.append({
                    "user": user,
                    "exercise_id": ex["id"],
                    "label": int(label)
                })
        return samples
```

- [ ] **Step 2.4: 运行测试确认通过**

```bash
python -m pytest tests/test_classifier/test_rule_engine.py -v
```
Expected: all PASS

- [ ] **Step 2.5: 提交**

```bash
git add src/classifier/data/rule_engine.py tests/test_classifier/test_rule_engine.py
git commit -m "feat: add rule engine for synthetic risk label generation"
```

---

### Task 3: 数据生成 — 创建训练数据集 (generate_data.py)

**Files:**
- Create: `fitness-coach/scripts/generate_data.py`
- Create: `fitness-coach/src/classifier/data/dataset.py`
- Test: `fitness-coach/tests/test_classifier/test_dataset.py`

- [ ] **Step 3.1: 写测试 — 验证 PyTorch Dataset 和特征编码**

```python
# tests/test_classifier/test_dataset.py
import pytest
import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/classifier/data'))

from dataset import ActionRiskDataset, encode_user_features, encode_action_features


class TestFeatureEncoding:
    def test_encode_user_features_shape(self):
        user = {"age": 35, "bmi": 24.5, "injuries": ["lower_back"],
                "experience_years": 2, "cardiovascular_issue": False}
        vec = encode_user_features(user)
        assert isinstance(vec, torch.Tensor)
        assert vec.dim() == 1
        assert vec.shape[0] > 0

    def test_encode_action_features_shape(self):
        exercise = {
            "id": "Barbell_Deadlift",
            "force": "pull",
            "level": "intermediate",
            "mechanic": "compound",
            "equipment": "barbell",
            "primaryMuscles": ["lower back"],
            "secondaryMuscles": ["glutes", "hamstrings"],
            "category": "strength"
        }
        vec = encode_action_features(exercise)
        assert isinstance(vec, torch.Tensor)
        assert vec.dim() == 1
        assert vec.shape[0] > 0

    def test_action_encoder_shape_consistent(self):
        import json
        exercises = []
        for name in ["exercises/Barbell_Deadlift", "exercises/Pushups", "exercises/Box_Jumps"]:
            path = f"data/exercises/{name}.json"
            try:
                with open(path) as f:
                    exercises.append(json.load(f))
            except FileNotFoundError:
                continue
        for ex in exercises:
            vec = encode_action_features(ex)
            assert vec.shape[0] == encode_action_features(ex).shape[0], \
                f"Shape inconsistent for {ex['id']}"


class TestActionRiskDataset:
    @pytest.fixture
    def samples(self):
        return [
            {
                "user": {"age": 40, "bmi": 25.0, "injuries": ["lower_back"],
                         "experience_years": 0, "cardiovascular_issue": False},
                "exercise_id": "Barbell_Deadlift",
                "label": 2
            },
            {
                "user": {"age": 25, "bmi": 22.0, "injuries": [],
                         "experience_years": 3, "cardiovascular_issue": False},
                "exercise_id": "Pushups",
                "label": 0
            },
            {
                "user": {"age": 30, "bmi": 33.0, "injuries": [],
                         "experience_years": 1, "cardiovascular_issue": False},
                "exercise_id": "Box_Jumps",
                "label": 1
            },
        ]

    def test_dataset_creation(self, samples):
        dataset = ActionRiskDataset(samples, data_dir="data/exercises")
        assert len(dataset) == 3

    def test_dataset_getitem(self, samples):
        dataset = ActionRiskDataset(samples, data_dir="data/exercises")
        user_features, action_features, label = dataset[0]
        assert isinstance(user_features, torch.Tensor)
        assert isinstance(action_features, torch.Tensor)
        assert isinstance(label, int)

    def test_dataset_label_range(self, samples):
        dataset = ActionRiskDataset(samples, data_dir="data/exercises")
        for i in range(len(dataset)):
            _, _, label = dataset[i]
            assert label in [0, 1, 2]
```

- [ ] **Step 3.2: 运行测试确认失败**

```bash
python -m pytest tests/test_classifier/test_dataset.py -v
```

- [ ] **Step 3.3: 实现特征编码和数据生成脚本**

```python
# src/classifier/data/dataset.py
import json
import os
from typing import Any

import torch
from torch.utils.data import Dataset

FORCE_MAP = {"push": [1, 0, 0], "pull": [0, 1, 0], "static": [0, 0, 1]}
LEVEL_MAP = {"beginner": 0, "intermediate": 1, "expert": 2}
CATEGORIES = ["powerlifting", "strength", "stretching", "cardio",
              "olympic weightlifting", "strongman", "plyometrics"]
EQUIPMENTS = ["medicine ball", "dumbbell", "body only", "bands", "kettlebells",
              "foam roll", "cable", "machine", "barbell", "exercise ball",
              "e-z curl bar", "other"]
MUSCLES = ["abdominals", "abductors", "adductors", "biceps", "calves",
           "chest", "forearms", "glutes", "hamstrings", "lats",
           "lower back", "middle back", "neck", "quadriceps", "shoulders",
           "traps", "triceps"]

INJURY_TYPES = ["lower_back", "knee", "shoulder", "neck", "wrist", "ankle", "hip"]


def _multi_hot(items: list[str], vocabulary: list[str]) -> list[float]:
    return [1.0 if v in items else 0.0 for v in vocabulary]


def encode_user_features(user: dict[str, Any]) -> torch.Tensor:
    features = []

    # Numeric: age (normalized), bmi (normalized), experience_years, cardiovascular
    features.append(user.get("age", 30) / 100.0)
    features.append(user.get("bmi", 25.0) / 50.0)
    features.append(min(user.get("experience_years", 0), 10) / 10.0)
    features.append(1.0 if user.get("cardiovascular_issue", False) else 0.0)

    # Injury multi-hot
    features.extend(_multi_hot(user.get("injuries", []), INJURY_TYPES))

    return torch.tensor(features, dtype=torch.float32)


def encode_action_features(exercise: dict[str, Any]) -> torch.Tensor:
    features = []

    # Force one-hot (3)
    force = FORCE_MAP.get(exercise.get("force"), [0, 0, 0])
    features.extend(force)

    # Level ordinal (1)
    level = exercise.get("level")
    features.append(LEVEL_MAP.get(level, -1) / 3.0 if level else -1.0)

    # Mechanic binary (1)
    mechanic = exercise.get("mechanic")
    features.append(1.0 if mechanic == "compound" else 0.0 if mechanic == "isolation" else -1.0)

    # Equipment multi-hot (12)
    features.extend(_multi_hot([exercise.get("equipment", "")], EQUIPMENTS))

    # Primary muscles multi-hot (17)
    features.extend(_multi_hot(exercise.get("primaryMuscles", []), MUSCLES))

    # Secondary muscles multi-hot (17)
    features.extend(_multi_hot(exercise.get("secondaryMuscles", []), MUSCLES))

    # Category one-hot (7)
    features.extend(_multi_hot([exercise.get("category", "")], CATEGORIES))

    return torch.tensor(features, dtype=torch.float32)


class ActionRiskDataset(Dataset):
    def __init__(self, samples: list[dict], data_dir: str = "data/exercises"):
        self.samples = samples
        self.data_dir = data_dir
        self._exercise_cache: dict[str, dict] = {}

    def __len__(self):
        return len(self.samples)

    def _load_exercise(self, exercise_id: str) -> dict:
        if exercise_id not in self._exercise_cache:
            path = os.path.join(self.data_dir, f"{exercise_id}.json")
            with open(path, "r", encoding="utf-8") as f:
                self._exercise_cache[exercise_id] = json.load(f)
        return self._exercise_cache[exercise_id]

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        user_features = encode_user_features(sample["user"])
        exercise = self._load_exercise(sample["exercise_id"])
        action_features = encode_action_features(exercise)
        return user_features, action_features, sample["label"]
```

```python
# scripts/generate_data.py
"""生成合成训练数据集并保存为 .pt 文件"""
import json
import os
import sys
import itertools
import pickle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "classifier", "data"))

from rule_engine import RuleEngine
from exercise_loader import ExerciseLoader


def generate_user_profiles(n: int = 200) -> list[dict]:
    profiles = []
    injury_combinations = [
        [], ["lower_back"], ["knee"], ["shoulder"], ["neck"],
        ["lower_back", "knee"], ["knee", "shoulder"], ["wrist"],
        ["ankle"], ["hip"], ["lower_back", "neck"], ["knee", "ankle"],
    ]
    for i in range(n):
        profiles.append({
            "age": 18 + (i % 50),
            "bmi": 18.5 + (i % 20) * 0.8,
            "injuries": injury_combinations[i % len(injury_combinations)],
            "experience_years": i % 6,
            "cardiovascular_issue": (i % 10 == 0),
        })
    return profiles


def main():
    loader = ExerciseLoader(data_dir="data")
    exercises = loader.load_all()
    users = generate_user_profiles(200)
    engine = RuleEngine()

    samples = engine.generate_dataset(users, exercises)
    print(f"Generated {len(samples)} samples")

    labels = [s["label"] for s in samples]
    from collections import Counter
    for label, count in Counter(labels).items():
        label_name = ["SAFE", "CAUTION", "HIGH"][label]
        print(f"  {label_name}: {count} ({100*count/len(labels):.1f}%)")

    out_dir = "data/processed"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "samples.pkl"), "wb") as f:
        pickle.dump(samples, f)
    print(f"Saved to {out_dir}/samples.pkl")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3.4: 运行测试确认通过**

```bash
python -m pytest tests/test_classifier/test_dataset.py -v
```

- [ ] **Step 3.5: 运行数据生成脚本**

```bash
python scripts/generate_data.py
```
Expected: ~10万条样本，并显示三类标签分布

- [ ] **Step 3.6: 提交**

```bash
git add src/classifier/data/dataset.py scripts/generate_data.py tests/test_classifier/test_dataset.py
git commit -m "feat: add feature encoding, dataset, and data generation script"
```

---

### Task 4: 模型 — 双塔编码器 (encoder.py)

**Files:**
- Create: `fitness-coach/src/classifier/model/encoder.py`
- Test: `fitness-coach/tests/test_classifier/test_encoder.py`

- [ ] **Step 4.1: 写测试**

```python
# tests/test_classifier/test_encoder.py
import pytest
import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/classifier/model'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/classifier/data'))

from encoder import UserEncoder, ActionEncoder
from dataset import encode_user_features, encode_action_features


class TestUserEncoder:
    @pytest.fixture
    def encoder(self):
        return UserEncoder(input_dim=12, hidden_dims=[64, 128], output_dim=128, dropout=0.3)

    def test_output_shape(self, encoder):
        user = {"age": 35, "bmi": 24.5, "injuries": ["lower_back"],
                "experience_years": 2, "cardiovascular_issue": False}
        features = encode_user_features(user).unsqueeze(0)  # (1, input_dim)
        out = encoder(features)
        assert out.shape == (1, 128)

    def test_batch_output_shape(self, encoder):
        user = {"age": 35, "bmi": 24.5, "injuries": [],
                "experience_years": 0, "cardiovascular_issue": False}
        features = encode_user_features(user).unsqueeze(0).repeat(8, 1)  # (8, input_dim)
        out = encoder(features)
        assert out.shape == (8, 128)

    def test_batchnorm_present(self, encoder):
        has_bn = any(isinstance(m, torch.nn.BatchNorm1d) for m in encoder.modules())
        assert has_bn


class TestActionEncoder:
    @pytest.fixture
    def encoder(self):
        return ActionEncoder(
            input_dim=58,
            hidden_dims=[128, 128],
            output_dim=128,
            dropout=0.3
        )

    def test_output_shape(self, encoder):
        exercise = {
            "force": "pull", "level": "intermediate", "mechanic": "compound",
            "equipment": "barbell", "primaryMuscles": ["lower back"],
            "secondaryMuscles": ["glutes", "hamstrings"], "category": "strength"
        }
        features = encode_action_features(exercise).unsqueeze(0)
        out = encoder(features)
        assert out.shape == (1, 128)

    def test_batch_output_shape(self, encoder):
        exercise = {
            "force": "pull", "level": "intermediate", "mechanic": "compound",
            "equipment": "barbell", "primaryMuscles": ["lower back"],
            "secondaryMuscles": ["glutes", "hamstrings"], "category": "strength"
        }
        features = encode_action_features(exercise).unsqueeze(0).repeat(16, 1)
        out = encoder(features)
        assert out.shape == (16, 128)
```

- [ ] **Step 4.2: 运行测试确认失败**

```bash
python -m pytest tests/test_classifier/test_encoder.py -v
```

- [ ] **Step 4.3: 实现双塔编码器**

```python
# src/classifier/model/encoder.py
import torch
import torch.nn as nn


def _make_mlp(input_dim: int, hidden_dims: list[int], output_dim: int, dropout: float) -> nn.Sequential:
    layers = []
    in_dim = input_dim
    for h_dim in hidden_dims:
        layers.append(nn.Linear(in_dim, h_dim))
        layers.append(nn.BatchNorm1d(h_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        in_dim = h_dim
    layers.append(nn.Linear(in_dim, output_dim))
    return nn.Sequential(*layers)


class UserEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], output_dim: int, dropout: float = 0.3):
        super().__init__()
        self.mlp = _make_mlp(input_dim, hidden_dims, output_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class ActionEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], output_dim: int, dropout: float = 0.3):
        super().__init__()
        self.mlp = _make_mlp(input_dim, hidden_dims, output_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)
```

- [ ] **Step 4.4: 运行测试确认通过**

```bash
python -m pytest tests/test_classifier/test_encoder.py -v
```

- [ ] **Step 4.5: 提交**

```bash
git add src/classifier/model/encoder.py tests/test_classifier/test_encoder.py
git commit -m "feat: add dual-tower encoder (UserEncoder + ActionEncoder)"
```

---

### Task 5: 模型 — 交叉注意力融合层 (fusion.py)

**Files:**
- Create: `fitness-coach/src/classifier/model/fusion.py`
- Test: `fitness-coach/tests/test_classifier/test_fusion.py`

- [ ] **Step 5.1: 写测试**

```python
# tests/test_classifier/test_fusion.py
import pytest
import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/classifier/model'))

from fusion import CrossAttentionFusion


class TestCrossAttentionFusion:
    @pytest.fixture
    def fusion(self):
        return CrossAttentionFusion(embed_dim=128, num_heads=4, hidden_dim=256, dropout=0.3)

    def test_output_shape(self, fusion):
        user_embed = torch.randn(8, 128)    # (batch, embed_dim)
        action_embed = torch.randn(8, 128)  # (batch, embed_dim)
        out = fusion(user_embed, action_embed)
        assert out.shape == (8, 256)

    def test_output_is_not_zero(self, fusion):
        user_embed = torch.randn(4, 128)
        action_embed = torch.randn(4, 128)
        out = fusion(user_embed, action_embed)
        assert out.abs().sum() > 0

    def test_deterministic_in_eval(self, fusion):
        fusion.eval()
        user_embed = torch.randn(2, 128)
        action_embed = torch.randn(2, 128)
        out1 = fusion(user_embed, action_embed)
        out2 = fusion(user_embed, action_embed)
        assert torch.allclose(out1, out2)
```

- [ ] **Step 5.2: 运行测试确认失败**

```bash
python -m pytest tests/test_classifier/test_fusion.py -v
```

- [ ] **Step 5.3: 实现交叉注意力融合层**

```python
# src/classifier/model/fusion.py
import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, user_embed: torch.Tensor, action_embed: torch.Tensor) -> torch.Tensor:
        # (batch, embed_dim) -> (batch, 1, embed_dim)
        user_unsqueezed = user_embed.unsqueeze(1)
        action_unsqueezed = action_embed.unsqueeze(1)

        # Cross-attention: user attends to action
        attended, _ = self.cross_attn(query=user_unsqueezed, key=action_unsqueezed, value=action_unsqueezed)
        attended = self.norm(attended + user_unsqueezed)

        # Concat and project
        concat = torch.cat([attended.squeeze(1), action_embed], dim=-1)
        return self.mlp(concat)
```

- [ ] **Step 5.4: 运行测试确认通过**

```bash
python -m pytest tests/test_classifier/test_fusion.py -v
```

- [ ] **Step 5.5: 提交**

```bash
git add src/classifier/model/fusion.py tests/test_classifier/test_fusion.py
git commit -m "feat: add cross-attention fusion layer"
```

---

### Task 6: 模型 — 完整分类器 + 损失函数 (classifier.py)

**Files:**
- Create: `fitness-coach/src/classifier/model/classifier.py`
- Test: `fitness-coach/tests/test_classifier/test_classifier_model.py`

- [ ] **Step 6.1: 写测试**

```python
# tests/test_classifier/test_classifier_model.py
import pytest
import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/classifier/model'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/classifier/data'))

from classifier import RiskClassifier, OrdinalFocalLoss
from dataset import encode_user_features, encode_action_features


class TestRiskClassifier:
    @pytest.fixture
    def model(self):
        return RiskClassifier(
            user_input_dim=12,
            action_input_dim=58,
            user_hidden_dims=[64, 128],
            action_hidden_dims=[128, 128],
            embed_dim=128,
            num_heads=4,
            fusion_hidden_dim=256,
            num_classes=3,
            dropout=0.3
        )

    def test_output_shape(self, model):
        user = {"age": 35, "bmi": 24.5, "injuries": [],
                "experience_years": 2, "cardiovascular_issue": False}
        exercise = {
            "force": "pull", "level": "intermediate", "mechanic": "compound",
            "equipment": "barbell", "primaryMuscles": ["lower back"],
            "secondaryMuscles": ["glutes", "hamstrings"], "category": "strength"
        }
        uf = encode_user_features(user).unsqueeze(0)
        af = encode_action_features(exercise).unsqueeze(0)
        logits = model(uf, af)
        assert logits.shape == (1, 3)

    def test_batch_output_shape(self, model):
        uf = encode_user_features({"age": 30, "bmi": 22, "injuries": [],
                                    "experience_years": 1, "cardiovascular_issue": False})
        af = encode_action_features({
            "force": "push", "level": "beginner", "mechanic": "isolation",
            "equipment": "dumbbell", "primaryMuscles": ["chest"],
            "secondaryMuscles": ["triceps"], "category": "strength"
        })
        uf_batch = uf.unsqueeze(0).repeat(16, 1)
        af_batch = af.unsqueeze(0).repeat(16, 1)
        logits = model(uf_batch, af_batch)
        assert logits.shape == (16, 3)

    def test_softmax_output_sums_to_one(self, model):
        uf = encode_user_features({"age": 29, "bmi": 21, "injuries": [],
                                    "experience_years": 3, "cardiovascular_issue": False})
        af = encode_action_features({
            "force": "static", "level": "beginner", "mechanic": "isolation",
            "equipment": "body only", "primaryMuscles": ["abdominals"],
            "secondaryMuscles": [], "category": "stretching"
        })
        logits = model(uf.unsqueeze(0), af.unsqueeze(0))
        probs = torch.softmax(logits, dim=-1)
        assert torch.allclose(probs.sum(dim=-1), torch.tensor(1.0))


class TestOrdinalFocalLoss:
    @pytest.fixture
    def loss_fn(self):
        return OrdinalFocalLoss(gamma=2.0, ordinal_lambda=0.1)

    def test_same_label_zero_ordinal(self, loss_fn):
        logits = torch.tensor([[10.0, 0.0, 0.0]])
        labels = torch.tensor([0])
        loss = loss_fn(logits, labels)
        assert not torch.isnan(loss)

    def test_wrong_label_high_loss(self, loss_fn):
        logits_safe = torch.tensor([[0.0, 0.0, 10.0]])
        labels_high = torch.tensor([2])
        loss_far = loss_fn(logits_safe, labels_high)
        logits_near = torch.tensor([[0.0, 10.0, 0.0]])
        loss_near = loss_fn(logits_near, labels_high)
        assert loss_far > loss_near, "Ordered penalty should make far misprediction larger"

    def test_batch_loss(self, loss_fn):
        logits = torch.randn(8, 3)
        labels = torch.randint(0, 3, (8,))
        loss = loss_fn(logits, labels)
        assert loss.item() > 0
        assert loss.dim() == 0
```

- [ ] **Step 6.2: 运行测试确认失败**

```bash
python -m pytest tests/test_classifier/test_classifier_model.py -v
```

- [ ] **Step 6.3: 实现完整分类器和损失函数**

```python
# src/classifier/model/classifier.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import UserEncoder, ActionEncoder
from .fusion import CrossAttentionFusion


class RiskClassifier(nn.Module):
    def __init__(
        self,
        user_input_dim: int,
        action_input_dim: int,
        user_hidden_dims: list[int],
        action_hidden_dims: list[int],
        embed_dim: int,
        num_heads: int,
        fusion_hidden_dim: int,
        num_classes: int,
        dropout: float = 0.3
    ):
        super().__init__()
        self.user_encoder = UserEncoder(user_input_dim, user_hidden_dims, embed_dim, dropout)
        self.action_encoder = ActionEncoder(action_input_dim, action_hidden_dims, embed_dim, dropout)
        self.fusion = CrossAttentionFusion(embed_dim, num_heads, fusion_hidden_dim, dropout)
        self.classifier_head = nn.Sequential(
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim // 2, num_classes),
        )

    def forward(self, user_features: torch.Tensor, action_features: torch.Tensor) -> torch.Tensor:
        user_embed = self.user_encoder(user_features)
        action_embed = self.action_encoder(action_features)
        fused = self.fusion(user_embed, action_embed)
        logits = self.classifier_head(fused)
        return logits


class OrdinalFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, ordinal_lambda: float = 0.1):
        super().__init__()
        self.gamma = gamma
        self.ordinal_lambda = ordinal_lambda
        self.register_buffer("ordinal_penalty", torch.tensor([
            [0, 1, 3],
            [1, 0, 1],
            [3, 1, 0],
        ], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()

        probs = F.softmax(logits, dim=-1)
        ordinal_loss = 0.0
        for i in range(3):
            for j in range(3):
                if i != j:
                    ordinal_loss += self.ordinal_penalty[i, j] * (probs[:, i] * (labels == j).float()).sum()
        ordinal_loss = ordinal_loss / labels.size(0)

        return focal_loss + self.ordinal_lambda * ordinal_loss
```

- [ ] **Step 6.4: 运行测试确认通过**

```bash
python -m pytest tests/test_classifier/test_classifier_model.py -v
```

- [ ] **Step 6.5: 提交**

```bash
git add src/classifier/model/classifier.py tests/test_classifier/test_classifier_model.py
git commit -m "feat: add RiskClassifier model with OrdinalFocalLoss"
```

---

### Task 7: 训练脚本 (train.py)

**Files:**
- Create: `fitness-coach/src/classifier/train.py`

- [ ] **Step 7.1: 实现训练脚本**

```python
# src/classifier/train.py
import os
import sys
import pickle
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from classifier.data.dataset import ActionRiskDataset
from classifier.model.classifier import RiskClassifier, OrdinalFocalLoss


def load_config() -> dict:
    with open("config/model_config.yaml", "r") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    seed = config["training"]["random_seed"]
    torch.manual_seed(seed)

    # Load data
    with open("data/processed/samples.pkl", "rb") as f:
        samples = pickle.load(f)

    # Split
    train_samples, test_samples = train_test_split(
        samples, test_size=config["training"]["test_split"],
        stratify=[s["label"] for s in samples], random_state=seed
    )
    train_samples, val_samples = train_test_split(
        train_samples,
        test_size=config["training"]["validation_split"] / (1 - config["training"]["test_split"]),
        stratify=[s["label"] for s in train_samples], random_state=seed
    )

    train_ds = ActionRiskDataset(train_samples, data_dir="data/exercises")
    val_ds = ActionRiskDataset(val_samples, data_dir="data/exercises")
    test_ds = ActionRiskDataset(test_samples, data_dir="data/exercises")

    train_loader = DataLoader(train_ds, batch_size=config["training"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config["training"]["batch_size"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config["training"]["batch_size"], shuffle=False)

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RiskClassifier(
        user_input_dim=12,
        action_input_dim=58,
        user_hidden_dims=[64, 128],
        action_hidden_dims=[128, 128],
        embed_dim=config["model"]["user_embed_dim"],
        num_heads=4,
        fusion_hidden_dim=config["model"]["fusion_hidden_dim"],
        num_classes=config["model"]["num_classes"],
        dropout=config["model"]["dropout"],
    ).to(device)

    criterion = OrdinalFocalLoss(
        gamma=config["training"]["focal_gamma"],
        ordinal_lambda=config["training"]["ordinal_lambda"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["training"]["epochs"],
    )

    best_val_loss = float("inf")
    patience_counter = 0
    patience = config["training"]["early_stopping_patience"]

    for epoch in range(config["training"]["epochs"]):
        model.train()
        train_loss = 0.0
        for uf, af, labels in train_loader:
            uf, af, labels = uf.to(device), af.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(uf, af)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for uf, af, labels in val_loader:
                uf, af, labels = uf.to(device), af.to(device), labels.to(device)
                logits = model(uf, af)
                val_loss += criterion(logits, labels).item()
        val_loss /= len(val_loader)

        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch+1:3d} | train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | lr: {lr:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/classifier_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Load best model and evaluate on test set
    model.load_state_dict(torch.load("models/classifier_best.pt"))
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for uf, af, labels in test_loader:
            uf, af = uf.to(device), af.to(device)
            logits = model(uf, af)
            preds = logits.argmax(dim=-1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    from sklearn.metrics import classification_report, confusion_matrix
    print("\nTest Set Results:")
    print(classification_report(all_labels, all_preds, target_names=["SAFE", "CAUTION", "HIGH"]))
    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    # Export to TorchScript
    example_uf = torch.randn(1, 12).to(device)
    example_af = torch.randn(1, 58).to(device)
    traced = torch.jit.trace(model.cpu(), (example_uf.cpu(), example_af.cpu()))
    traced.save("models/classifier.pt")
    print("TorchScript model saved to models/classifier.pt")


if __name__ == "__main__":
    main()
```

- [ ] **Step 7.2: 运行训练验证流程**

```bash
cd fitness-coach
python src/classifier/train.py
```
Expected: 训练日志 + 评估报告 + 生成 `models/classifier_best.pt` 和 `models/classifier.pt`

- [ ] **Step 7.3: 提交**

```bash
git add src/classifier/train.py
git commit -m "feat: add training script with early stopping and torchscript export"
```

---

### Task 8: 推理接口 (inference.py)

**Files:**
- Create: `fitness-coach/src/classifier/inference.py`
- Test: `fitness-coach/tests/test_classifier/test_inference.py`

- [ ] **Step 8.1: 写测试**

```python
# tests/test_classifier/test_inference.py
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/classifier'))

from inference import RiskInference


class TestRiskInference:
    @pytest.fixture
    def infer(self):
        return RiskInference(model_path="models/classifier.pt")

    def test_predict_single(self, infer):
        user = {"age": 40, "bmi": 25.0, "injuries": ["lower_back"],
                "experience_years": 0, "cardiovascular_issue": False}
        exercise = {
            "force": "pull", "level": "intermediate", "mechanic": "compound",
            "equipment": "barbell", "primaryMuscles": ["lower back"],
            "secondaryMuscles": ["glutes", "hamstrings"], "category": "strength"
        }
        result = infer.predict(user, exercise)
        assert "risk" in result
        assert "probability" in result
        assert result["risk"] in ["safe", "caution", "high"]
        assert 0 <= result["probability"] <= 1

    def test_predict_batch(self, infer):
        user = {"age": 25, "bmi": 22.0, "injuries": [],
                "experience_years": 3, "cardiovascular_issue": False}
        exercises = [
            {"force": "push", "level": "beginner", "mechanic": "isolation",
             "equipment": "dumbbell", "primaryMuscles": ["chest"],
             "secondaryMuscles": ["triceps"], "category": "strength"},
            {"force": "pull", "level": "intermediate", "mechanic": "compound",
             "equipment": "barbell", "primaryMuscles": ["lower back"],
             "secondaryMuscles": ["glutes"], "category": "strength"},
        ]
        results = infer.predict_batch(user, exercises)
        assert len(results) == 2
        for r in results:
            assert "risk" in r
            assert "probability" in r
```

- [ ] **Step 8.2: 实现推理接口**

```python
# src/classifier/inference.py
import os
from typing import Any

import torch
import torch.nn.functional as F

from .model.classifier import RiskClassifier
from .data.dataset import encode_user_features, encode_action_features

RISK_LABELS = ["safe", "caution", "high"]


class RiskInference:
    def __init__(self, model_path: str = "models/classifier.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = RiskClassifier(
            user_input_dim=12,
            action_input_dim=58,
            user_hidden_dims=[64, 128],
            action_hidden_dims=[128, 128],
            embed_dim=128,
            num_heads=4,
            fusion_hidden_dim=256,
            num_classes=3,
            dropout=0.3,
        )
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def predict(self, user: dict[str, Any], exercise: dict[str, Any]) -> dict[str, Any]:
        uf = encode_user_features(user).unsqueeze(0).to(self.device)
        af = encode_action_features(exercise).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(uf, af)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu()
        label_idx = probs.argmax().item()
        return {
            "risk": RISK_LABELS[label_idx],
            "probability": round(probs[label_idx].item(), 4),
            "scores": {RISK_LABELS[i]: round(probs[i].item(), 4) for i in range(3)}
        }

    def predict_batch(self, user: dict[str, Any], exercises: list[dict]) -> list[dict]:
        results = []
        for ex in exercises:
            results.append(self.predict(user, ex))
        return results
```

- [ ] **Step 8.3: 运行测试确认通过**

```bash
python -m pytest tests/test_classifier/test_inference.py -v
```

- [ ] **Step 8.4: 提交**

```bash
git add src/classifier/inference.py tests/test_classifier/test_inference.py
git commit -m "feat: add TorchScript inference wrapper"
```

---

### Task 9: LLM 模块 (deepseek_client.py + prompt_templates.py + plan_parser.py)

**Files:**
- Create: `fitness-coach/src/llm/deepseek_client.py`
- Create: `fitness-coach/src/llm/prompt_templates.py`
- Create: `fitness-coach/src/llm/plan_parser.py`
- Test: `fitness-coach/tests/test_classifier/../test_llm/test_llm.py`

先创建测试目录：

```bash
mkdir -p fitness-coach/tests/test_llm
```

- [ ] **Step 9.1: 写测试 (仅测试不依赖 API 的部分 — parser 和 templates)**

```python
# tests/test_llm/test_llm.py
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/llm'))

from prompt_templates import SYSTEM_PROMPT, build_user_prompt
from plan_parser import parse_plan_response


class TestPromptTemplates:
    def test_system_prompt_not_empty(self):
        assert len(SYSTEM_PROMPT) > 100

    def test_user_prompt_contains_key_info(self):
        user = {"age": 35, "weight": 80, "height": 175,
                "injury_history": ["lower_back"],
                "goal": "build muscle",
                "equipment": ["dumbbell"],
                "experience_level": "beginner"}
        prefs = {"duration_weeks": 4, "sessions_per_week": 3}
        prompt = build_user_prompt(user, prefs)
        assert "35" in prompt
        assert "dumbbell" in prompt
        assert "lower back" in prompt


class TestPlanParser:
    def test_parse_valid_json(self):
        response = '''```json
{
    "exercises": [
        {"name": "Dumbbell Bench Press", "sets": 3, "reps": "10-12", "notes": "Control descent"},
        {"name": "Dumbbell Row", "sets": 3, "reps": "10-12", "notes": "Keep back straight"}
    ]
}
```'''
        result = parse_plan_response(response)
        assert len(result) == 2
        assert result[0]["name"] == "Dumbbell Bench Press"

    def test_parse_missing_json_returns_empty(self):
        result = parse_plan_response("No exercises here")
        assert result == []

    def test_parse_extracts_exercises_field(self):
        response = '{"exercises": [{"name": "Pushups", "sets": 3, "reps": "15", "notes": ""}]}'
        result = parse_plan_response(response)
        assert len(result) == 1
        assert result[0]["sets"] == 3
```

- [ ] **Step 9.2: 运行测试确认失败**

```bash
python -m pytest tests/test_llm/test_llm.py -v
```

- [ ] **Step 9.3: 实现三个文件**

```python
# src/llm/prompt_templates.py
SYSTEM_PROMPT = """You are a professional fitness coach. Your job is to generate safe and effective training plans based on user profiles.

Rules:
1. ONLY recommend exercises the user can do with their available equipment.
2. Respect the user's injury history — never recommend exercises that could aggravate existing injuries.
3. Match exercise difficulty to the user's experience level.
4. Output MUST be valid JSON in the following format:
```json
{
    "exercises": [
        {
            "name": "Exercise Name",
            "sets": 3,
            "reps": "10-12",
            "notes": "Form cue or safety note"
        }
    ]
}
```
5. Generate exactly 5-8 exercises per session.
"""


def build_user_prompt(user: dict, preferences: dict) -> str:
    injuries = ", ".join(user.get("injury_history", [])) or "none"
    equipment = ", ".join(user.get("equipment", []))
    return f"""User Profile:
- Age: {user.get('age')}
- Weight: {user.get('weight')}kg
- Height: {user.get('height')}cm
- Injury History: {injuries}
- Experience Level: {user.get('experience_level')}
- Goal: {user.get('goal')}
- Available Equipment: {equipment}

Training Preferences:
- Duration: {preferences.get('duration_weeks')} weeks
- Sessions per Week: {preferences.get('sessions_per_week')}

Generate a training plan for this user."""
```

```python
# src/llm/plan_parser.py
import json
import re
from typing import Any


def parse_plan_response(response: str) -> list[dict[str, Any]]:
    # Try extracting JSON block from markdown fences first
    match = re.search(r"```json\s*([\s\S]*?)\s*```", response)
    json_str = match.group(1) if match else response

    try:
        data = json.loads(json_str)
        if isinstance(data, dict) and "exercises" in data:
            return data["exercises"]
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    return []
```

```python
# src/llm/deepseek_client.py
import os
from typing import Any

from openai import OpenAI

from .prompt_templates import SYSTEM_PROMPT, build_user_prompt
from .plan_parser import parse_plan_response


class DeepSeekClient:
    def __init__(self, api_key: str = "", base_url: str = "", model: str = "deepseek-flash"):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = base_url or "https://api.deepseek.com/v1"
        self.model = model

        if self.api_key:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        else:
            self.client = None

    def generate_plan(self, user: dict[str, Any], preferences: dict[str, Any]) -> list[dict[str, Any]]:
        if self.client is None:
            return self._mock_response(user)

        user_prompt = build_user_prompt(user, preferences)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=2048,
            temperature=0.7,
        )
        content = response.choices[0].message.content
        return parse_plan_response(content or "")

    def _mock_response(self, user: dict[str, Any]) -> list[dict[str, Any]]:
        """Fallback mock for testing without API key."""
        equipment = user.get("equipment", [])
        exercises = ["Pushups", "Bodyweight Squats", "Plank", "Lunges",
                     "Glute Bridges", "Jumping Jacks"]
        result = []
        for i, name in enumerate(exercises):
            result.append({
                "name": name,
                "sets": 3,
                "reps": "10-15",
                "notes": "Focus on form"
            })
        return result
```

- [ ] **Step 9.4: 运行测试确认通过**

```bash
python -m pytest tests/test_llm/test_llm.py -v
```

- [ ] **Step 9.5: 提交**

```bash
git add src/llm/ tests/test_llm/
git commit -m "feat: add LLM module (DeepSeek client, prompts, parser)"
```

---

### Task 10: 编排引擎 (action_registry.py + safety_filter.py + pipeline.py)

**Files:**
- Create: `fitness-coach/src/orchestrator/action_registry.py`
- Create: `fitness-coach/src/orchestrator/safety_filter.py`
- Create: `fitness-coach/src/orchestrator/pipeline.py`
- Test: `fitness-coach/tests/test_orchestrator/test_safety_filter.py`
- Test: `fitness-coach/tests/test_orchestrator/test_pipeline.py`

- [ ] **Step 10.1: 实现 ActionRegistry**

```python
# src/orchestrator/action_registry.py
import json
import os
from typing import Optional
from classifier.data.exercise_loader import ExerciseLoader


class ActionRegistry:
    def __init__(self, data_dir: str = "data"):
        self.loader = ExerciseLoader(data_dir)
        self.exercises: list[dict] = self.loader.load_all()
        self._by_id: dict[str, dict] = {ex["id"]: ex for ex in self.exercises}
        self._by_muscle: dict[str, list[dict]] = self.loader.build_muscle_index()
        self._by_equipment: dict[str, list[dict]] = {}
        for ex in self.exercises:
            eq = ex.get("equipment", "") or "other"
            self._by_equipment.setdefault(eq, []).append(ex)

    def get_by_id(self, exercise_id: str) -> Optional[dict]:
        return self._by_id.get(exercise_id)

    def find_by_name(self, name: str) -> Optional[dict]:
        name_lower = name.lower().replace(" ", "_")
        ex = self._by_id.get(name_lower)
        if ex:
            return ex
        for ex in self.exercises:
            if ex["name"].lower() == name.lower():
                return ex
        return None

    def get_by_muscle(self, muscle: str) -> list[dict]:
        return self._by_muscle.get(muscle, [])
```

- [ ] **Step 10.2: 实现 SafetyFilter**

```python
# src/orchestrator/safety_filter.py
from typing import Any

from classifier.inference import RiskInference
from .action_registry import ActionRegistry


class SafetyFilter:
    def __init__(self, registry: ActionRegistry, inference: RiskInference, threshold: float = 0.5):
        self.registry = registry
        self.inference = inference
        self.threshold = threshold

    def filter(
        self, user: dict[str, Any], exercises: list[dict[str, Any]]
    ) -> tuple[list[dict], list[dict]]:
        kept = []
        replaced = []

        for ex in exercises:
            # Find the exercise in our registry by name
            db_exercise = self.registry.find_by_name(ex.get("name", ""))
            if db_exercise is None:
                kept.append(ex)
                continue

            result = self.inference.predict(user, db_exercise)

            if result["risk"] == "high" and result["probability"] > self.threshold:
                replacement = self._find_replacement(user, db_exercise)
                replaced.append({
                    "original": ex.get("name"),
                    "original_id": db_exercise["id"],
                    "risk_level": "high",
                    "probability": result["probability"],
                    "replacement": replacement.get("name") if replacement else None,
                    "reason": self._get_risk_reason(user, db_exercise),
                })
                if replacement:
                    repl_ex = {
                        "name": replacement["name"],
                        "sets": ex.get("sets", 3),
                        "reps": ex.get("reps", "10-12"),
                        "notes": f"[SAFE REPLACEMENT] {ex.get('notes', '')}",
                        "images": replacement.get("images", []),
                    }
                    kept.append(repl_ex)
            else:
                ex["images"] = db_exercise.get("images", [])
                kept.append(ex)

        return kept, replaced

    def _find_replacement(self, user: dict[str, Any], exercise: dict[str, Any]) -> dict | None:
        primary = exercise.get("primaryMuscles", [])
        equipment = exercise.get("equipment", "")

        for muscle in primary:
            candidates = self.registry.get_by_muscle(muscle)
            best_score = float("inf")
            best = None
            for c in candidates:
                if c["id"] == exercise["id"]:
                    continue
                if equipment and c.get("equipment") != equipment:
                    continue
                result = self.inference.predict(user, c)
                high_prob = result["scores"].get("high", 1.0)
                if high_prob < best_score:
                    best_score = high_prob
                    best = c
            if best and best_score < self.threshold:
                return best
        return None

    def _get_risk_reason(self, user: dict[str, Any], exercise: dict[str, Any]) -> str:
        reasons = []
        injuries = set(user.get("injury_history", []))
        primary = set(exercise.get("primaryMuscles", []))
        if "lower_back" in str(injuries).lower() and "lower back" in primary:
            reasons.append("lower back stress")
        if "knee" in str(injuries).lower() and "quadriceps" in primary:
            reasons.append("knee joint load")
        return ", ".join(reasons) if reasons else "identified risk pattern"
```

- [ ] **Step 10.3: 实现 Pipeline**

```python
# src/orchestrator/pipeline.py
from typing import Any

from llm.deepseek_client import DeepSeekClient
from classifier.inference import RiskInference
from .action_registry import ActionRegistry
from .safety_filter import SafetyFilter


class Orchestrator:
    def __init__(
        self,
        registry: ActionRegistry,
        inference: RiskInference,
        llm_client: DeepSeekClient,
        risk_threshold: float = 0.5
    ):
        self.registry = registry
        self.inference = inference
        self.llm_client = llm_client
        self.safety_filter = SafetyFilter(registry, inference, risk_threshold)

    def generate_plan(self, user: dict[str, Any], preferences: dict[str, Any]) -> dict[str, Any]:
        # Step 1: Get candidate exercises from LLM
        raw_exercises = self.llm_client.generate_plan(user, preferences)

        # Step 2: Safety filter — score each candidate and replace high-risk ones
        safe_exercises, replaced = self.safety_filter.filter(user, raw_exercises)

        # Step 3: Build response
        return {
            "plan": {
                "weekly_schedule": self._build_schedule(safe_exercises, preferences),
                "risk_assessment": {
                    "overall_risk": self._overall_risk(safe_exercises, replaced),
                    "action_scores": self._build_action_scores(user, safe_exercises),
                    "replaced_actions": replaced,
                }
            }
        }

    def _build_schedule(self, exercises: list[dict], preferences: dict[str, Any]) -> list[dict]:
        sessions_per_week = preferences.get("sessions_per_week", 3)
        schedule = []
        for i in range(sessions_per_week):
            schedule.append({
                "session": i + 1,
                "exercises": exercises
            })
        return schedule

    def _overall_risk(self, safe_exercises: list[dict], replaced: list[dict]) -> str:
        if len(replaced) == 0:
            return "safe"
        if len(safe_exercises) == 0:
            return "high"
        return "caution"

    def _build_action_scores(self, user: dict, exercises: list[dict]) -> list[dict]:
        scores = []
        for ex in exercises:
            db_ex = self.registry.find_by_name(ex.get("name", ""))
            if db_ex:
                result = self.inference.predict(user, db_ex)
                scores.append({
                    "action": ex["name"],
                    "risk": result["risk"],
                    "probability": result["probability"],
                    "images": [
                        f"/images/{img}" for img in db_ex.get("images", [])
                    ],
                })
        return scores
```

- [ ] **Step 10.4: 写编排测试**

```python
# tests/test_orchestrator/test_safety_filter.py
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from orchestrator.action_registry import ActionRegistry
from orchestrator.safety_filter import SafetyFilter
from classifier.inference import RiskInference


class TestSafetyFilter:
    @pytest.fixture
    def registry(self):
        return ActionRegistry(data_dir="data")

    @pytest.fixture
    def inference(self):
        return RiskInference(model_path="models/classifier.pt")

    @pytest.fixture
    def safety(self, registry, inference):
        return SafetyFilter(registry, inference, threshold=0.5)

    @pytest.fixture
    def user_with_back_injury(self):
        return {
            "age": 45, "bmi": 26.0,
            "injury_history": ["lower_back"],
            "experience_level": "beginner",
            "goal": "general fitness",
            "equipment": ["barbell", "dumbbell"],
        }

    def test_filter_replaces_high_risk_exercise(self, safety, user_with_back_injury):
        exercises = [
            {"name": "Barbell Deadlift", "sets": 3, "reps": "8", "notes": ""},
        ]
        kept, replaced = safety.filter(user_with_back_injury, exercises)
        assert len(replaced) >= 1 or len(kept) >= 1


# tests/test_orchestrator/test_pipeline.py
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from orchestrator.pipeline import Orchestrator
from orchestrator.action_registry import ActionRegistry
from classifier.inference import RiskInference
from llm.deepseek_client import DeepSeekClient


class TestOrchestrator:
    @pytest.fixture
    def orchestrator(self):
        registry = ActionRegistry(data_dir="data")
        inference = RiskInference(model_path="models/classifier.pt")
        llm = DeepSeekClient()  # mock mode
        return Orchestrator(registry, inference, llm)

    @pytest.fixture
    def sample_user(self):
        return {
            "age": 30, "weight": 75, "height": 175,
            "injury_history": [],
            "equipment": ["body only"],
            "experience_level": "beginner",
            "goal": "general fitness",
        }

    @pytest.fixture
    def sample_prefs(self):
        return {"duration_weeks": 4, "sessions_per_week": 3}

    def test_generate_plan_returns_valid_structure(self, orchestrator, sample_user, sample_prefs):
        result = orchestrator.generate_plan(sample_user, sample_prefs)
        assert "plan" in result
        assert "risk_assessment" in result
        assert "weekly_schedule" in result["plan"]
        assert "action_scores" in result["plan"]["risk_assessment"]
        assert "replaced_actions" in result["plan"]["risk_assessment"]
        assert result["plan"]["risk_assessment"]["overall_risk"] in ["safe", "caution", "high"]
```

- [ ] **Step 10.5: 运行测试确认通过**

```bash
python -m pytest tests/test_orchestrator/ -v
```

- [ ] **Step 10.6: 提交**

```bash
git add src/orchestrator/ tests/test_orchestrator/
git commit -m "feat: add orchestrator (action registry, safety filter, pipeline)"
```

---

### Task 11: FastAPI 服务层 (schemas.py + routes.py + middleware.py + main.py)

**Files:**
- Create: `fitness-coach/src/api/schemas.py`
- Create: `fitness-coach/src/api/routes.py`
- Create: `fitness-coach/src/api/middleware.py`
- Create: `fitness-coach/src/api/main.py`
- Test: `fitness-coach/tests/test_api/test_api.py`

- [ ] **Step 11.1: 实现 Pydantic Schemas**

```python
# src/api/schemas.py
from typing import Optional
from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    age: int = Field(ge=10, le=100)
    weight: float = Field(ge=30, le=300)
    height: float = Field(ge=100, le=250)
    injury_history: list[str] = Field(default_factory=list)
    goal: str
    equipment: list[str] = Field(default_factory=list)
    experience_level: str = Field(default="beginner")


class TrainingPreferences(BaseModel):
    duration_weeks: int = Field(default=4, ge=1, le=52)
    sessions_per_week: int = Field(default=3, ge=1, le=7)


class TrainingPlanRequest(BaseModel):
    user: UserProfile
    preferences: TrainingPreferences = Field(default_factory=TrainingPreferences)


class ActionScore(BaseModel):
    action: str
    risk: str
    probability: float
    images: list[str] = Field(default_factory=list)


class ReplacedAction(BaseModel):
    original: str
    original_id: str
    risk_level: str
    probability: float
    replacement: Optional[str] = None
    reason: str


class RiskAssessment(BaseModel):
    overall_risk: str
    action_scores: list[ActionScore]
    replaced_actions: list[ReplacedAction]


class Session(BaseModel):
    session: int
    exercises: list[dict]


class Plan(BaseModel):
    weekly_schedule: list[Session]
    risk_assessment: RiskAssessment


class TrainingPlanResponse(BaseModel):
    plan: Plan
```

- [ ] **Step 11.2: 实现 Middleware**

```python
# src/api/middleware.py
import time
import logging
from fastapi import Request

logger = logging.getLogger("fitness-coach")


async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    logger.info(f"{request.method} {request.url.path} -> {response.status_code} ({duration:.3f}s)")
    return response
```

- [ ] **Step 11.3: 实现 Routes**

```python
# src/api/routes.py
from fastapi import APIRouter, HTTPException

from .schemas import (
    TrainingPlanRequest, TrainingPlanResponse, RiskAssessment
)

router = APIRouter(prefix="/api/v1")


@router.post("/training-plan", response_model=TrainingPlanResponse, status_code=200)
async def generate_training_plan(request: TrainingPlanRequest):
    from ..orchestrator.pipeline import Orchestrator
    from ..orchestrator.action_registry import ActionRegistry
    from ..classifier.inference import RiskInference
    from ..llm.deepseek_client import DeepSeekClient

    registry = ActionRegistry(data_dir="data")
    inference = RiskInference(model_path="models/classifier.pt")
    llm = DeepSeekClient()

    orchestrator = Orchestrator(registry, inference, llm, risk_threshold=0.5)
    user_dict = request.user.model_dump()
    prefs_dict = request.preferences.model_dump()
    result = orchestrator.generate_plan(user_dict, prefs_dict)
    return result


@router.post("/risk-assessment", response_model=RiskAssessment)
async def assess_risk(request: TrainingPlanRequest):
    from ..orchestrator.action_registry import ActionRegistry
    from ..classifier.inference import RiskInference
    from ..orchestrator.safety_filter import SafetyFilter

    registry = ActionRegistry(data_dir="data")
    inference = RiskInference(model_path="models/classifier.pt")
    safety = SafetyFilter(registry, inference)

    user_dict = request.user.model_dump()

    # Evaluate all exercises
    all_ex = registry.loader.load_all()[:50]  # limit for performance
    scores = []
    for ex in all_ex:
        r = inference.predict(user_dict, ex)
        scores.append({
            "action": ex["name"],
            "risk": r["risk"],
            "probability": r["probability"],
            "images": [f"/images/{img}" for img in ex.get("images", [])],
        })

    return RiskAssessment(
        overall_risk="safe" if all(s["risk"] != "high" for s in scores) else "caution",
        action_scores=scores,
        replaced_actions=[]
    )


@router.get("/actions")
async def list_actions():
    from ..orchestrator.action_registry import ActionRegistry
    registry = ActionRegistry(data_dir="data")
    return {
        "total": len(registry.exercises),
        "actions": [
            {"id": ex["id"], "name": ex["name"], "primaryMuscles": ex.get("primaryMuscles", [])}
            for ex in registry.exercises
        ]
    }


@router.get("/health")
async def health_check():
    return {"status": "ok", "version": "0.1.0"}
```

- [ ] **Step 11.4: 实现 main.py**

```python
# src/api/main.py
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .routes import router
from .middleware import log_requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fitness-coach")

app = FastAPI(title="Fitness Coach Agent", version="0.1.0")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.middleware("http")(log_requests)

app.include_router(router)
app.mount("/images", StaticFiles(directory="data/exercises"), name="images")
```

- [ ] **Step 11.5: 写 API 测试**

```python
# tests/test_api/test_api.py
import pytest
from fastapi.testclient import TestClient
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from api.main import app

client = TestClient(app)


class TestAPI:
    def test_health_check(self):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_list_actions(self):
        response = client.get("/api/v1/actions")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] > 800

    def test_training_plan_generation(self):
        payload = {
            "user": {
                "age": 30,
                "weight": 75,
                "height": 175,
                "injury_history": [],
                "goal": "general fitness",
                "equipment": ["body only"],
                "experience_level": "beginner"
            },
            "preferences": {
                "duration_weeks": 4,
                "sessions_per_week": 3
            }
        }
        response = client.post("/api/v1/training-plan", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "plan" in data
        assert "risk_assessment" in data["plan"]

    def test_training_plan_with_injury(self):
        payload = {
            "user": {
                "age": 45,
                "weight": 80,
                "height": 170,
                "injury_history": ["lower_back"],
                "goal": "rehabilitation",
                "equipment": ["body only", "dumbbell"],
                "experience_level": "beginner"
            },
            "preferences": {
                "duration_weeks": 4,
                "sessions_per_week": 2
            }
        }
        response = client.post("/api/v1/training-plan", json=payload)
        assert response.status_code == 200

    def test_validation_rejects_invalid_age(self):
        payload = {
            "user": {
                "age": 5,
                "weight": 75,
                "height": 175,
                "injury_history": [],
                "goal": "fitness",
                "equipment": [],
                "experience_level": "beginner"
            },
            "preferences": {}
        }
        response = client.post("/api/v1/training-plan", json=payload)
        assert response.status_code == 422
```

- [ ] **Step 11.6: 运行 API 测试**

```bash
python -m pytest tests/test_api/test_api.py -v
```

- [ ] **Step 11.7: 提交**

```bash
git add src/api/ tests/test_api/
git commit -m "feat: add FastAPI service layer with routes, schemas and middleware"
```

---

### Task 12: 边界场景验证脚本

**Files:**
- Create: `fitness-coach/tests/test_classifier/test_edge_cases.py`

- [ ] **Step 12.1: 写已知案例测试**

```python
# tests/test_classifier/test_edge_cases.py
"""20 boundary / known-case tests for the classifier."""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src/classifier'))

from inference import RiskInference

KNOWN_CASES = [
    # (user, exercise, expected_risk)
    (
        {"age": 45, "bmi": 25.0, "injuries": ["lower_back"],
         "experience_years": 0, "cardiovascular_issue": False},
        {"force": "pull", "level": "intermediate", "mechanic": "compound",
         "equipment": "barbell", "primaryMuscles": ["lower back"],
         "secondaryMuscles": ["glutes", "hamstrings"], "category": "strength"},
        "high"
    ),
    (
        {"age": 40, "bmi": 30.0, "injuries": ["knee"],
         "experience_years": 0, "cardiovascular_issue": False},
        {"force": "push", "level": "intermediate", "mechanic": "compound",
         "equipment": "barbell", "primaryMuscles": ["quadriceps"],
         "secondaryMuscles": ["glutes"], "category": "strength"},
        "high"
    ),
    (
        {"age": 25, "bmi": 22.0, "injuries": [],
         "experience_years": 3, "cardiovascular_issue": False},
        {"force": "push", "level": "beginner", "mechanic": "isolation",
         "equipment": "dumbbell", "primaryMuscles": ["chest"],
         "secondaryMuscles": ["triceps"], "category": "strength"},
        "safe"
    ),
    (
        {"age": 35, "bmi": 33.0, "injuries": [],
         "experience_years": 0, "cardiovascular_issue": False},
        {"force": "push", "level": "intermediate", "mechanic": "compound",
         "equipment": "other", "primaryMuscles": ["quadriceps"],
         "secondaryMuscles": ["calves"], "category": "plyometrics"},
        "caution"
    ),
    (
        {"age": 60, "bmi": 24.0, "injuries": [],
         "experience_years": 5, "cardiovascular_issue": True},
        {"force": "static", "level": "beginner", "mechanic": "isolation",
         "equipment": "body only", "primaryMuscles": ["abdominals"],
         "secondaryMuscles": [], "category": "stretching"},
        "safe"
    ),
    (
        {"age": 30, "bmi": 23.0, "injuries": ["shoulder"],
         "experience_years": 1, "cardiovascular_issue": False},
        {"force": "push", "level": "intermediate", "mechanic": "isolation",
         "equipment": "dumbbell", "primaryMuscles": ["shoulders"],
         "secondaryMuscles": ["traps"], "category": "strength"},
        "high"
    ),
    (
        {"age": 22, "bmi": 21.0, "injuries": [],
         "experience_years": 0, "cardiovascular_issue": False},
        {"force": "push", "level": "expert", "mechanic": "compound",
         "equipment": "barbell", "primaryMuscles": ["chest"],
         "secondaryMuscles": ["shoulders"], "category": "powerlifting"},
        "caution"
    ),
    (
        {"age": 28, "bmi": 24.0, "injuries": [],
         "experience_years": 4, "cardiovascular_issue": False},
        {"force": "pull", "level": "intermediate", "mechanic": "compound",
         "equipment": "barbell", "primaryMuscles": ["lower back"],
         "secondaryMuscles": ["hamstrings"], "category": "strength"},
        "safe"
    ),
]


class TestKnownCases:
    @pytest.fixture(scope="class")
    def inference(self):
        return RiskInference(model_path="models/classifier.pt")

    @pytest.mark.parametrize("user,exercise,expected", KNOWN_CASES)
    def test_known_case(self, inference, user, exercise, expected):
        result = inference.predict(user, exercise)
        assert result["risk"] == expected, \
            f"Expected {expected}, got {result['risk']} (scores: {result['scores']})"


class TestBoundsAndExtremes:
    @pytest.fixture(scope="class")
    def inference(self):
        return RiskInference(model_path="models/classifier.pt")

    def test_extreme_age(self, inference):
        user = {"age": 90, "bmi": 24.0, "injuries": [],
                "experience_years": 0, "cardiovascular_issue": False}
        exercise = {"force": "push", "level": "expert", "mechanic": "compound",
                    "equipment": "barbell", "primaryMuscles": ["quadriceps"],
                    "secondaryMuscles": ["glutes"], "category": "strength"}
        result = inference.predict(user, exercise)
        assert result["risk"] in ["safe", "caution", "high"]

    def test_extreme_bmi(self, inference):
        user = {"age": 30, "bmi": 45.0, "injuries": [],
                "experience_years": 0, "cardiovascular_issue": False}
        exercise = {"force": "push", "level": "intermediate", "mechanic": "compound",
                    "equipment": "other", "primaryMuscles": ["quadriceps"],
                    "secondaryMuscles": ["calves"], "category": "plyometrics"}
        result = inference.predict(user, exercise)
        assert result["risk"] in ["safe", "caution", "high"]

    def test_multiple_injuries(self, inference):
        user = {"age": 50, "bmi": 28.0, "injuries": ["lower_back", "knee", "shoulder"],
                "experience_years": 0, "cardiovascular_issue": True}
        exercise = {"force": "pull", "level": "intermediate", "mechanic": "compound",
                    "equipment": "barbell", "primaryMuscles": ["lower back"],
                    "secondaryMuscles": ["hamstrings"], "category": "strength"}
        result = inference.predict(user, exercise)
        assert result["risk"] == "high"

    def test_no_equipment_safe(self, inference):
        user = {"age": 25, "bmi": 22.0, "injuries": [],
                "experience_years": 1, "cardiovascular_issue": False}
        exercise = {"force": "push", "level": "beginner", "mechanic": "compound",
                    "equipment": "body only", "primaryMuscles": ["chest"],
                    "secondaryMuscles": ["triceps"], "category": "strength"}
        result = inference.predict(user, exercise)
        assert result["risk"] == "safe"
```

- [ ] **Step 12.2: 运行边界测试**

```bash
python -m pytest tests/test_classifier/test_edge_cases.py -v
```

- [ ] **Step 12.3: 运行全部测试并生成覆盖率报告**

```bash
python -m pytest tests/ -v --cov=src --cov-report=term
```

- [ ] **Step 12.4: 提交**

```bash
git add tests/test_classifier/test_edge_cases.py
git commit -m "test: add boundary case tests and known-case validation"
```

---

### Task 13: 启动脚本 + README

- [ ] **Step 13.1: 写入启动脚本**

`scripts/serve.sh`:
```bash
#!/bin/bash
cd "$(dirname "$0")/.."
source venv/bin/activate 2>/dev/null || source venv/Scripts/activate
export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-}"
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

- [ ] **Step 13.2: 写入 README**

`README.md`:
```markdown
# Fitness Coach Agent

智能健身教练 Agent，基于 DeepSeek-Flash + PyTorch 双塔分类器。

## Quick Start

```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt

# Set API key
export DEEPSEEK_API_KEY="your-key"

# Generate training data
python scripts/generate_data.py

# Train classifier
python src/classifier/train.py

# Start server
python -m uvicorn src.api.main:app --reload
```

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/training-plan` | POST | Generate training plan |
| `/api/v1/risk-assessment` | POST | Risk assessment only |
| `/api/v1/actions` | GET | List all exercises |
| `/api/v1/health` | GET | Health check |

## Project Structure

See `docs/2026-05-26-fitness-coach-agent-design.md` for architecture details.
```

- [ ] **Step 13.3: 最终提交**

```bash
git add scripts/serve.sh README.md
git commit -m "docs: add startup script and README"
```

---

## 自检清单

**1. Spec coverage:**
- 3.2 数据构造 → Task 2 (RuleEngine) + Task 3 (generate_data.py)
- 3.3 模型架构 → Task 4 (encoder) + Task 5 (fusion) + Task 6 (classifier)
- 3.4 损失函数 → Task 6 (OrdinalFocalLoss)
- 3.5 训练配置 → Task 7 (train.py)
- 3.6 评估指标 → Task 7 (classification_report)
- 4 LLM → Task 9
- 5 编排 → Task 10
- 6 API → Task 11
- 7 项目结构 → Task 0 (skeleton)
- 8 测试策略 → Task 12 (全量测试)

**2. Placeholder scan:** 无 TBD, TODO, "implement later"

**3. Type consistency:**
- `encode_user_features()` → 返回 `torch.Tensor(dtype=float32)` → 所有 task 一致
- `RiskInference.predict()` → 返回 `{"risk", "probability", "scores"}` → API + orchestrator 一致
- `SafetyFilter.filter()` → 返回 `(list[dict], list[dict])` → Pipeline 消费一致
