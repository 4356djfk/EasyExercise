# Fitness Coach Agent

基于 DeepSeek-Flash + PyTorch 双塔分类器的智能健身教练 Agent。

## Quick Start

```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt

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
