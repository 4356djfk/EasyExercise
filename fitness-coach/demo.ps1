$env:DEEPSEEK_API_KEY = "your-deepseek-api-key-here"
$env:PYTHONPATH = "src"

function Show-Menu {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "  Fitness Coach Demo" -ForegroundColor Yellow
    Write-Host "  LLM (DeepSeek) + PyTorch Classifier" -ForegroundColor Yellow
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "1. Start server (http://localhost:8000)"
    Write-Host "2. Training plan - beginner, no injury"
    Write-Host "3. Training plan - lower back injury + dumbbell"
    Write-Host "4. Risk assessment - 50 exercises scored"
    Write-Host "5. Safety filter - high risk replacement"
    Write-Host "6. Open Swagger docs in browser"
    Write-Host "7. Run all 59 tests"
    Write-Host "0. Exit"
    Write-Host ""
}

function Start-Server {
    Write-Host "Starting server on http://localhost:8000 ..." -ForegroundColor Green
    Write-Host "Endpoints:"
    Write-Host "  GET  /api/v1/health"
    Write-Host "  GET  /api/v1/actions"
    Write-Host "  POST /api/v1/training-plan"
    Write-Host "  POST /api/v1/risk-assessment"
    Write-Host "  Swagger: http://localhost:8000/docs"
    Write-Host ""
    python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
}

function Demo-Plan-Beginner {
    Write-Host "`n[Training Plan] Age 30, beginner, bodyweight only..." -ForegroundColor Green
    python -c @"
import requests, json
r = requests.post('http://localhost:8000/api/v1/training-plan', json={
    'user': {'age':30,'weight':75,'height':175,'injury_history':[],
             'goal':'general fitness','equipment':['body only'],'experience_level':'beginner'},
    'preferences': {'duration_weeks':4,'sessions_per_week':3}
})
d = r.json()
print('\n=== Session 1 ===')
for e in d['plan']['weekly_schedule'][0]['exercises']:
    print(f"  {e['name']:30s} {e['sets']}x{e['reps']:8s}  {e['notes'][:40]}")
print(f"\nRisk: {d['plan']['risk_assessment']['overall_risk']}")
print(f"Replaced: {len(d['plan']['risk_assessment']['replaced_actions'])} exercises")
"@
}

function Demo-Plan-Injury {
    Write-Host "`n[Training Plan] Age 45, lower back injury, dumbbell only..." -ForegroundColor Green
    python -c @"
import requests, json
r = requests.post('http://localhost:8000/api/v1/training-plan', json={
    'user': {'age':45,'weight':80,'height':170,'injury_history':['lower_back'],
             'goal':'build muscle','equipment':['dumbbell'],'experience_level':'beginner'},
    'preferences': {'duration_weeks':4,'sessions_per_week':3}
})
d = r.json()
ra = d['plan']['risk_assessment']
print(f'\nRisk: {ra[\"overall_risk\"]} | Replaced: {len(ra[\"replaced_actions\"])} exercises')
for rp in ra['replaced_actions']:
    print(f'  REPLACED: {rp[\"original\"]} -> {rp[\"replacement\"] or \"(removed)\"}')
    print(f'    Reason: {rp[\"reason\"]}')
print('\n=== Session 1 ===')
for e in d['plan']['weekly_schedule'][0]['exercises']:
    risk = next((s['risk'] for s in ra['action_scores'] if s['action']==e['name']), 'N/A')
    print(f"  [{risk:6s}] {e['name']:30s} {e['sets']}x{e['reps']:8s}")
"@
}

function Demo-Risk-Assessment {
    Write-Host "`n[Risk Assessment] Lower back injury user x 50 exercises..." -ForegroundColor Green
    python -c @"
import requests, json
r = requests.post('http://localhost:8000/api/v1/risk-assessment', json={
    'user': {'age':40,'weight':80,'height':175,'injury_history':['lower_back'],
             'goal':'rehabilitation','equipment':['barbell','dumbbell'],'experience_level':'beginner'},
    'preferences': {'duration_weeks':1,'sessions_per_week':1}
})
d = r.json()
high = [s for s in d['action_scores'] if s['risk']=='high']
caution = [s for s in d['action_scores'] if s['risk']=='caution']
safe = [s for s in d['action_scores'] if s['risk']=='safe']
print(f'Overall: {d[\"overall_risk\"]}')
print(f'HIGH: {len(high)} | CAUTION: {len(caution)} | SAFE: {len(safe)}')
print('\n--- HIGH risk exercises ---')
for s in high[:8]:
    print(f"  {s['action']:35s} prob={s['probability']:.2f}")
print('\n--- CAUTION exercises ---')
for s in caution[:5]:
    print(f"  {s['action']:35s} prob={s['probability']:.2f}")
"@
}

function Demo-Safety-Filter {
    Write-Host "`n[Safety Filter] Deep dive - how classifier + filter work together" -ForegroundColor Green
    python -c @"
import sys, os
sys.path.insert(0, 'src')
from orchestrator.action_registry import ActionRegistry
from orchestrator.safety_filter import SafetyFilter
from classifier.inference import RiskInference

registry = ActionRegistry(data_dir='data')
inference = RiskInference(model_path='models/classifier.pt')
safety = SafetyFilter(registry, inference)

# User with lower back injury
user = {
    'age': 45, 'bmi': 26,
    'injury_history': ['lower_back'],
    'experience_level': 'beginner',
    'goal': 'general fitness',
    'equipment': ['barbell', 'dumbbell']
}

# Three test exercises
exercises = [
    {'name': 'Barbell Deadlift', 'sets': 3, 'reps': '8', 'notes': 'Standard deadlift'},
    {'name': 'Dumbbell Bench Press', 'sets': 3, 'reps': '10', 'notes': 'Bench press'},
    {'name': 'Plank', 'sets': 3, 'reps': '30s', 'notes': 'Core stability'},
]

print('\n=== PyTorch Classifier Scores ===')
for ex in exercises:
    db_ex = registry.find_by_name(ex['name'])
    if db_ex:
        r = inference.predict(user, db_ex)
        s = r['scores']
        print(f"  {ex['name']:25s} -> {r['risk']:6s}  [safe={s['safe']:.2f} caution={s['caution']:.2f} high={s['high']:.2f}]")

print('\n=== Safety Filter Result ===')
kept, replaced = safety.filter(user, exercises)
print(f'Kept: {len(kept)} | Replaced: {len(replaced)}')
for ex in kept:
    print(f'  + {ex[\"name\"]}')
for rp in replaced:
    print(f'  - {rp[\"original\"]} -> {rp[\"replacement\"] or \"no replacement\"}')
    print(f'    Reason: {rp[\"reason\"]}')
    print(f'    Risk probability: {rp[\"probability\"]}')

print('\n=== Architecture ===')
print('  User Profile -> DeepSeek LLM -> Raw Plan')
print('  Raw Plan -> PyTorch Classifier -> Risk Scores')
print('  Risk Scores -> Safety Filter -> Safe Plan')
"@
}

function Open-Swagger {
    Write-Host "Opening http://localhost:8000/docs ..." -ForegroundColor Green
    Start-Process "http://localhost:8000/docs"
}

function Run-Tests {
    Write-Host "`nRunning all tests..." -ForegroundColor Green
    python -m pytest tests/ -v
}

# Main loop
do {
    Show-Menu
    $choice = Read-Host "Select [0-7]"
    switch ($choice) {
        '0' { Write-Host "Bye!" }
        '1' { Start-Server }
        '2' { Demo-Plan-Beginner }
        '3' { Demo-Plan-Injury }
        '4' { Demo-Risk-Assessment }
        '5' { Demo-Safety-Filter }
        '6' { Open-Swagger }
        '7' { Run-Tests }
        default { Write-Host "Invalid option" -ForegroundColor Red }
    }
} while ($choice -ne '0')
