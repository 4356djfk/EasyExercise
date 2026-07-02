@echo off
chcp 65001 >nul
setlocal

set DEEPSEEK_API_KEY=your-deepseek-api-key-here
set PYTHONPATH=src

echo.
echo ╔══════════════════════════════════════════════════════╗
echo ║    健身教练Agent Demo - 基于 LLM + PyTorch 分类器     ║
echo ╚══════════════════════════════════════════════════════╝
echo.

:menu
echo ┌──────────────────────────────────────────────────────┐
echo │  1. 启动 API 服务器 (http://localhost:8000)          │
echo │  2. 生成训练计划 (初学者, 无伤病史)                   │
echo │  3. 生成训练计划 (下背伤 + 哑铃)                      │
echo │  4. 风险评估 (50个动作 x 下背伤用户)                  │
echo │  5. 安全过滤器演示 (高风险动作替换)                   │
echo │  6. 查看 API 文档 (Swagger)                           │
echo │  7. 运行全部测试                                      │
echo │  0. 退出                                              │
echo └──────────────────────────────────────────────────────┘
echo.
set /p choice="选择 [0-7]: "

if "%choice%"=="0" exit /b

if "%choice%"=="1" (
    echo.
    echo [启动服务器] http://localhost:8000
    echo API 端点:
    echo   GET  /api/v1/health
    echo   GET  /api/v1/actions
    echo   POST /api/v1/training-plan
    echo   POST /api/v1/risk-assessment
    echo   Swagger: http://localhost:8000/docs
    echo.
    python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
    goto menu
)

if "%choice%"=="2" (
    echo.
    echo [生成训练计划] 30岁初学者, 无伤病, 徒手训练...
    python -c "import requests,json; r=requests.post('http://localhost:8000/api/v1/training-plan',json={'user':{'age':30,'weight':75,'height':175,'injury_history':[],'goal':'general fitness','equipment':['body only'],'experience_level':'beginner'},'preferences':{'duration_weeks':4,'sessions_per_week':3}}); d=r.json(); print('\n=== 周计划 ==='); [print(f'\n--- 第{s[\"session\"]}次训练 ---') or [print(f'  {e[\"name\"]:30s} {e[\"sets\"]}x{e[\"reps\"]}') for e in s['exercises']] for s in d['plan']['weekly_schedule'][:3]]; print(f'\n=== 安全评估: {d[\"plan\"][\"risk_assessment\"][\"overall_risk\"]} ==='); print(f'替换动作数: {len(d[\"plan\"][\"risk_assessment\"][\"replaced_actions\"])}')"
    echo.
    goto menu
)

if "%choice%"=="3" (
    echo.
    echo [生成训练计划] 45岁, 下背伤, 哑铃...
    python -c "import requests,json; r=requests.post('http://localhost:8000/api/v1/training-plan',json={'user':{'age':45,'weight':80,'height':170,'injury_history':['lower_back'],'goal':'build muscle','equipment':['dumbbell'],'experience_level':'beginner'},'preferences':{'duration_weeks':4,'sessions_per_week':3}}); d=r.json(); ra=d['plan']['risk_assessment']; print(f'\n=== 安全评估: {ra[\"overall_risk\"]} ==='); print(f'替换动作: {len(ra[\"replaced_actions\"])} 个'); [print(f'  - {rp[\"original\"]} -> {rp[\"replacement\"] or \"(已移除)\"}') for rp in ra['replaced_actions']]; print('\n=== 第一节课 ==='); [print(f'  {e[\"name\"]:30s} {e[\"sets\"]}x{e[\"reps\"]:8s}  风险:{next((s[\"risk\"] for s in ra[\"action_scores\"] if s[\"action\"]==e[\"name\"]),\"N/A\"):>6s}') for e in d['plan']['weekly_schedule'][0]['exercises']]"
    echo.
    goto menu
)

if "%choice%"=="4" (
    echo.
    echo [风险评估] 下背伤用户 x 前10个动作...
    python -c "import requests,json; r=requests.post('http://localhost:8000/api/v1/risk-assessment',json={'user':{'age':40,'weight':80,'height':175,'injury_history':['lower_back'],'goal':'rehabilitation','equipment':['barbell','dumbbell'],'experience_level':'beginner'},'preferences':{'duration_weeks':1,'sessions_per_week':1}}); d=r.json(); print(f'总体风险: {d[\"overall_risk\"]}\n'); high=[s for s in d['action_scores'] if s['risk']=='high']; caution=[s for s in d['action_scores'] if s['risk']=='caution']; safe=[s for s in d['action_scores'] if s['risk']=='safe']; print(f'高风险: {len(high)} | 谨慎: {len(caution)} | 安全: {len(safe)}\n'); print('=== 高风险动作 (前5个) ==='); [print(f'  {s[\"action\"]:35s} {s[\"probability\"]:.2f}') for s in high[:5]]; print('\n=== 需要谨慎的动作 (前5个) ==='); [print(f'  {s[\"action\"]:35s} {s[\"probability\"]:.2f}') for s in caution[:5]]"
    echo.
    goto menu
)

if "%choice%"=="5" (
    echo.
    echo [安全过滤器演示] 下背伤用户训练计划安全检查...
    python -c "import sys,os;sys.path.insert(0,'src');from orchestrator.action_registry import ActionRegistry;from orchestrator.safety_filter import SafetyFilter;from classifier.inference import RiskInference;registry=ActionRegistry(data_dir='data');inference=RiskInference(model_path='models/classifier.pt');safety=SafetyFilter(registry,inference);user={'age':45,'bmi':26,'injury_history':['lower_back'],'experience_level':'beginner','goal':'general fitness','equipment':['barbell','dumbbell']};exercises=[{'name':'Barbell Deadlift','sets':3,'reps':'8','notes':'标准硬拉'},{'name':'Dumbbell Bench Press','sets':3,'reps':'10','notes':'哑铃卧推'},{'name':'Plank','sets':3,'reps':'30s','notes':'平板支撑'}];print('\n=== 分类器评分 ===');[print(f'  {e[\"name\"]:25s} -> {inference.predict(user,registry.find_by_name(e[\"name\"]))[\"risk\"]:6s}  scores={inference.predict(user,registry.find_by_name(e[\"name\"]))[\"scores\"]}') for e in exercises];kept,replaced=safety.filter(user,exercises);print(f'\n=== 过滤结果 ===');print(f'保留: {len(kept)}个 | 替换: {len(replaced)}个');[print(f'  + {e[\"name\"]}') for e in kept];print();[print(f'  - {r[\"original\"]} -> {r[\"replacement\"] or \"无替代\"}\n    原因: {r[\"reason\"]}\n    风险概率: {r[\"probability\"]}') for r in replaced]"
    echo.
    goto menu
)

if "%choice%"=="6" (
    echo.
    echo 请在浏览器中打开: http://localhost:8000/docs
    echo  (服务器必须先启动 - 选择菜单 1)
    echo.
    goto menu
)

if "%choice%"=="7" (
    echo.
    echo [运行全部测试] ...
    python -m pytest tests/ -v
    echo.
    goto menu
)

echo 无效选项，请重新选择
goto menu
