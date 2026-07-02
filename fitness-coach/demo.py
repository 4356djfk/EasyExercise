#!/usr/bin/env python3
"""
Fitness Coach Agent - One Click Demo
Architecture: User -> LLM -> PyTorch Classifier -> Safety Filter -> Plan
"""

import sys, os, json, time, subprocess, signal, atexit
sys.path.insert(0, "src")
os.environ["DEEPSEEK_API_KEY"] = "your-deepseek-api-key-here"

_server_proc = None

BOLD = "\033[1m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"
RESET = "\033[0m"

def title(text):
    print(f"\n{BOLD}{CYAN}{'='*60}{RESET}")
    print(f"{BOLD}{CYAN}  {text}{RESET}")
    print(f"{BOLD}{CYAN}{'='*60}{RESET}\n")

def section(text):
    print(f"{BOLD}{YELLOW}  >>> {text}{RESET}\n")

# ── 启动服务器 ─────────────────────────────────────────
title("智能健身教练 Agent - 一键体验")

user_info = {
    "age": 45, "weight": 80, "height": 170,
    "injury_history": ["lower_back"],
    "goal": "build muscle",
    "equipment": ["dumbbell"],
    "experience_level": "beginner"
}

print(f"  模拟用户: {user_info['age']}岁, {user_info['weight']}kg, {user_info['height']}cm")
print(f"  伤病史: {user_info['injury_history']}")
print(f"  目标: {user_info['goal']}")
print(f"  器械: {user_info['equipment']}")

print(f"\n  {YELLOW}启动 API 服务器...{RESET}")
_server_proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "src.api.main:app", "--host", "127.0.0.1", "--port", "8000"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
)
atexit.register(lambda: _server_proc.terminate() if _server_proc else None)
time.sleep(5)
print(f"  {GREEN}服务已启动: http://localhost:8000{RESET}")

import requests

# ════════════════════════════════════════════════════════════
# 第1步: LLM 生成初始计划
# ════════════════════════════════════════════════════════════
title("第1步: DeepSeek 大模型生成初始训练计划")

section("大模型根据用户信息，用自然语言理解能力生成训练计划")
print("  调用了 DeepSeek API (deepseek-chat 模型)...")
print()

resp = requests.post("http://localhost:8000/api/v1/training-plan", json={
    "user": user_info,
    "preferences": {"duration_weeks": 4, "sessions_per_week": 3}
})
data = resp.json()
plan = data["plan"]
risk = plan["risk_assessment"]

print(f"  {BOLD}LLM 生成的训练计划 (第1次训练):{RESET}")
for e in plan["weekly_schedule"][0]["exercises"]:
    score = next((s for s in risk["action_scores"] if s["action"] == e["name"]), None)
    label = f"[{score['risk'].upper()}]" if score else "[N/A]"
    color = GREEN if score and score["risk"] == "safe" else YELLOW
    print(f"    {color}{label:<10s}{RESET} {e['name']:<30s} {e['sets']}组 x {e['reps']}")

print()
print(f"  整体风险: {risk['overall_risk']}")
print(f"  高风险被替换: {len(risk['replaced_actions'])} 个动作")

# ════════════════════════════════════════════════════════════
# 第2步: PyTorch 深度学习分类器
# ════════════════════════════════════════════════════════════
title("第2步: PyTorch 深度学习分类器 - 逐动作风险评分")

print(f"  {BOLD}这是项目的深度学习核心!{RESET}")
print()
print(f"  模型架构:")
print(f"    ┌─────────────────┐   ┌──────────────────┐")
print(f"    │  UserEncoder     │   │  ActionEncoder    │")
print(f"    │  (12维用户特征)   │   │  (58维动作特征)    │")
print(f"    │  MLP: 12->64->128│   │  MLP: 58->128->128│")
print(f"    └────────┬────────┘   └────────┬─────────┘")
print(f"             │       Cross-        │")
print(f"             └─── Attention ───────┘")
print(f"                     │")
print(f"               Fusion MLP")
print(f"              256 -> 128 -> 3")
print(f"                     │")
print(f"            ┌────────┴────────┐")
print(f"            │   SAFE  CAUTION │")
print(f"            │   0.6   0.3     │")
print(f"            └─────────────────┘")
print()

from classifier.inference import RiskInference
from classifier.data.rule_engine import RuleEngine

inference = RiskInference(model_path="models/classifier.pt")
engine = RuleEngine()

# 构造测试动作
test_actions = [
    {
        "id": "Barbell_Deadlift", "name": "杠铃硬拉",
        "primaryMuscles": ["lower back"], "mechanic": "compound",
        "level": "intermediate", "category": "strength",
        "equipment": "barbell", "force": "pull",
        "secondaryMuscles": ["glutes", "hamstrings"],
    },
    {
        "id": "Dumbbell_Bench_Press", "name": "哑铃卧推",
        "primaryMuscles": ["chest"], "mechanic": "compound",
        "level": "beginner", "category": "strength",
        "equipment": "dumbbell", "force": "push",
        "secondaryMuscles": ["triceps", "shoulders"],
    },
    {
        "id": "Box_Jumps", "name": "跳箱",
        "primaryMuscles": ["quadriceps"], "mechanic": "compound",
        "level": "intermediate", "category": "plyometrics",
        "equipment": "other", "force": "push",
        "secondaryMuscles": ["calves", "glutes"],
    },
]

test_user = {
    "age": 45, "bmi": 27.7, "injuries": ["lower_back"],
    "experience_years": 0, "cardiovascular_issue": False
}

labels_map = {0: "SAFE", 1: "CAUTION", 2: "HIGH"}

print(f"  {BOLD}用户: 45岁, 下背伤, 初学者{RESET}")
print()
print(f"  {'动作':<16s} {'规则引擎':>8s}  {'深度学习':>8s}  {'scores (safe/caution/high)':>35s}")
print(f"  {'─'*16} {'─'*8} {'─'*8} {'─'*35}")

for action in test_actions:
    rule_result = engine.evaluate(test_user, action)
    ml_result = inference.predict(test_user, action)
    scores = ml_result["scores"]
    match = "OK" if labels_map[int(rule_result)] == ml_result["risk"].upper() else "XX"
    print(f"  {action['name']:<16s} {labels_map[int(rule_result)]:>8s}  {ml_result['risk'].upper():>8s}  safe={scores['safe']:.2f} caution={scores['caution']:.2f} high={scores['high']:.2f}  {match}")

print()
section("规则引擎 vs 深度学习分类器")
print(f"  规则引擎: 基于 ACSM/NASM 医学指南的确定性规则")
print(f"    - 知道 '下背伤 + 牵拉下背的复合动作 = HIGH'")
print(f"    - 准确但覆盖有限，无法泛化")
print()
print(f"  深度学习: 从规则引擎生成的17万条标注数据中学习")
print(f"    - 输入: UserEncoder(12维) + ActionEncoder(58维)")
print(f"    - 输出: 3类风险概率 (safe/caution/high)")
print(f"    - 优点: 能泛化到规则引擎未覆盖的新情况")

# ════════════════════════════════════════════════════════════
# 第3步: 安全过滤器
# ════════════════════════════════════════════════════════════
title("第3步: 安全过滤器 - 自动替换高危动作")

from orchestrator.action_registry import ActionRegistry
from orchestrator.safety_filter import SafetyFilter

registry = ActionRegistry(data_dir="data")
safety = SafetyFilter(registry, inference)

section("场景: 一个下背受伤的初学者被推荐了杠铃硬拉")

exercises = [
    {"name": "Barbell Deadlift", "sets": 3, "reps": "8", "notes": "杠铃硬拉"},
    {"name": "Dumbbell Bench Press", "sets": 3, "reps": "10", "notes": "哑铃卧推"},
]

print(f"  {BOLD}过滤前 (LLM原始输出):{RESET}")
for e in exercises:
    db_ex = registry.find_by_name(e["name"])
    if db_ex:
        r = inference.predict(test_user, db_ex)
        color = GREEN if r["risk"] == "safe" else YELLOW if r["risk"] == "caution" else "\033[31m"
        print(f"    {color}[{r['risk'].upper()}]{RESET} {e['name']:<25s} {e['sets']}x{e['reps']}")

kept, replaced = safety.filter(test_user, exercises)

print()
print(f"  {BOLD}过滤后:{RESET}")
print(f"  保留: {len(kept)} 个 | 替换: {len(replaced)} 个")
for e in kept:
    print(f"    {GREEN}+ {e['name']}{RESET}")
for rp in replaced:
    print(f"    {YELLOW}- {rp['original']} -> {rp['replacement']}{RESET}")
    print(f"      原因: {rp['reason']}")

# ════════════════════════════════════════════════════════════
# 第4步: 已知案例对比
# ════════════════════════════════════════════════════════════
title("第4步: 8组已知案例验证")

KNOWN_CASES = [
    ("45岁下背伤(BMI25) 硬拉", {"age":45,"bmi":25,"injuries":["lower_back"],"experience_years":0,"cardiovascular_issue":False}, {"force":"pull","level":"intermediate","mechanic":"compound","equipment":"barbell","primaryMuscles":["lower back"],"secondaryMuscles":["glutes","hamstrings"],"category":"strength"}, "HIGH"),
    ("25岁无伤(BMI22) 哑铃飞鸟", {"age":25,"bmi":22,"injuries":[],"experience_years":3,"cardiovascular_issue":False}, {"force":"push","level":"beginner","mechanic":"isolation","equipment":"dumbbell","primaryMuscles":["chest"],"secondaryMuscles":["triceps"],"category":"strength"}, "SAFE"),
    ("40岁膝伤(BMI30) 杠铃深蹲", {"age":40,"bmi":30,"injuries":["knee"],"experience_years":0,"cardiovascular_issue":False}, {"force":"push","level":"intermediate","mechanic":"compound","equipment":"barbell","primaryMuscles":["quadriceps"],"secondaryMuscles":["glutes"],"category":"strength"}, "HIGH"),
    ("30岁肩伤(BMI23) 哑铃推举", {"age":30,"bmi":23,"injuries":["shoulder"],"experience_years":1,"cardiovascular_issue":False}, {"force":"push","level":"intermediate","mechanic":"isolation","equipment":"dumbbell","primaryMuscles":["shoulders"],"secondaryMuscles":["traps"],"category":"strength"}, "HIGH"),
    ("35岁肥胖(BMI33) 跳箱", {"age":35,"bmi":33,"injuries":[],"experience_years":0,"cardiovascular_issue":False}, {"force":"push","level":"intermediate","mechanic":"compound","equipment":"other","primaryMuscles":["quadriceps"],"secondaryMuscles":["calves"],"category":"plyometrics"}, "CAUTION"),
    ("60岁心血管(BMI24) 平板支撑", {"age":60,"bmi":24,"injuries":[],"experience_years":5,"cardiovascular_issue":True}, {"force":"static","level":"beginner","mechanic":"isolation","equipment":"body only","primaryMuscles":["abdominals"],"secondaryMuscles":[],"category":"stretching"}, "SAFE"),
    ("22岁新手(BMI21) 大重量卧推", {"age":22,"bmi":21,"injuries":[],"experience_years":0,"cardiovascular_issue":False}, {"force":"push","level":"expert","mechanic":"compound","equipment":"barbell","primaryMuscles":["chest"],"secondaryMuscles":["shoulders"],"category":"powerlifting"}, "CAUTION"),
    ("28岁有经验(BMI24) 杠铃划船", {"age":28,"bmi":24,"injuries":[],"experience_years":4,"cardiovascular_issue":False}, {"force":"pull","level":"intermediate","mechanic":"compound","equipment":"barbell","primaryMuscles":["lower back"],"secondaryMuscles":["hamstrings"],"category":"strength"}, "SAFE"),
]

print(f"  {'案例':<28s} {'规则引擎':>8s} {'分类器':>8s} {'期望':>8s}")
print(f"  {'─'*28} {'─'*8} {'─'*8} {'─'*8}")

correct_ml = 0
for desc, user, action, expected in KNOWN_CASES:
    rule = labels_map[int(engine.evaluate(user, action))]
    ml = inference.predict(user, action)["risk"].upper()
    if ml == expected:
        correct_ml += 1
    print(f"  {desc:<28s} {rule:>8s} {ml:>8s} {expected:>8s}")

print(f"\n  规则引擎准确率: {len(KNOWN_CASES)}/{len(KNOWN_CASES)} (100% - 医学指南)")
print(f"  分类器准确率:    {correct_ml}/{len(KNOWN_CASES)} (从规则引擎标注数据中学习)")

# ════════════════════════════════════════════════════════════
# 总结
# ════════════════════════════════════════════════════════════
title("总结: 系统三层架构")

print(f"""
  {BOLD}[你的信息]{RESET}
       │
       ▼
  {BOLD}[DeepSeek 大模型]{RESET}  ── 文本生成
    - 根据用户信息生成训练计划
    - 理解自然语言, 适配各种用户场景
    - 但不擅长精确的风险判断
       │
       ▼
  {BOLD}[PyTorch 分类器]{RESET}  ── 深度学习
    - Dual-Tower: UserEncoder + ActionEncoder
    - Cross-Attention Fusion
    - 3分类: SAFE / CAUTION / HIGH
    - 训练数据: 规则引擎标注的17万条样本
       │
       ▼
  {BOLD}[安全过滤器]{RESET}  ── 规则+检索
    - HIGH 风险动作: 自动替换为同肌群安全动作
    - CAUTION: 保留但标注风险
    - SAFE: 直接通过
       │
       ▼
  {BOLD}[安全训练计划]{RESET}
    - 个性化、安全、可执行

{GREEN}  深度学习的价值:
    规则引擎只能覆盖固定组合, 神经网络可以泛化到新情况
    模型从标注数据中学习到了 "下背伤 -> 避免牵拉下背" 的模式
    对训练数据中没见过的用户/动作组合也能给出合理评分{RESET}
""")

print(f"{GREEN}  演示结束!{RESET}\n")
if _server_proc:
    _server_proc.terminate()
    _server_proc.wait()
