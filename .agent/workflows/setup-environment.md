---
description: How to set up and activate the UV virtual environment for this project
---

# AskCare 健康諮詢模型 - 環境設定工作流程

## 前置條件
- macOS with Apple Silicon (M1/M2/M3)
- UV 已安裝 (透過 `curl -LsSf https://astral.sh/uv/install.sh | sh`)

## 環境設定步驟

// turbo-all

### 1. 進入專案目錄
專案位置: `/Users/caocharles/Library/CloudStorage/OneDrive-個人/GitHub/claude_test/AskCare`

### 2. 建立虛擬環境（如果尚未建立）
```bash
uv venv --python 3.11
```

### 3. 啟動虛擬環境
```bash
source .venv/bin/activate
```

### 4. 安裝專案依賴
```bash
uv pip install -r requirements.txt
```

### 5. 驗證環境
```bash
python -c "import mlx; print(f'MLX version: {mlx.__version__}')"
```

## 專案結構
```
AskCare/
├── .agent/workflows/          # AI 工作流程記錄
├── config/                    # 訓練配置檔
├── scripts/                   # 開發腳本
│   ├── 01_download_dataset.py
│   ├── 02_convert_to_traditional.py
│   ├── 03_prepare_training_data.py
│   ├── 04_train_model.py
│   ├── 05_test_model.py
│   └── 06_gradio_app.py
├── data/                      # 資料目錄
│   ├── raw/                   # 原始資料
│   ├── processed/             # 處理後資料
│   └── final/                 # 訓練資料
├── outputs/                   # 輸出目錄
│   ├── checkpoints/           # 訓練檢查點
│   └── models/                # 最終模型
└── requirements.txt           # Python 依賴
```

## 重要提醒
- Hugging Face Token 需要設定為環境變數: `export HF_TOKEN=your_token_here`
- Gemma 模型需要先在 Hugging Face 網站上同意使用條款
