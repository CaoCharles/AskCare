#!/usr/bin/env python3
"""
04_train_model.py
使用 MLX-LM 進行 LoRA 微調訓練

此腳本使用 Apple MLX 框架在本地端訓練健康諮詢模型
"""

import os
import sys
import yaml
import subprocess
from pathlib import Path
from datetime import datetime

# 設定路徑
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data" / "final"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

def load_config():
    """載入訓練配置"""
    config_path = CONFIG_DIR / "training_config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def main():
    print("=" * 60)
    print("Step 4: LoRA 模型訓練")
    print("=" * 60)
    
    # 檢查 HF Token
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("❌ 錯誤: 未設定 HF_TOKEN 環境變數")
        print("   請執行: export HF_TOKEN=your_token_here")
        sys.exit(1)
    
    # 載入配置
    config = load_config()
    
    # 設定路徑
    adapter_dir = OUTPUT_DIR / "adapters"
    lora_config = CONFIG_DIR / "lora_config.yaml"
    
    # 確保目錄存在
    adapter_dir.mkdir(parents=True, exist_ok=True)
    
    # 訓練參數
    model_name = config['model']['name']
    num_iters = config['training']['num_iterations']
    batch_size = config['training']['batch_size']
    learning_rate = config['training']['learning_rate']
    
    print(f"\n📋 訓練配置:")
    print(f"   基礎模型: {model_name}")
    print(f"   LoRA 配置: {lora_config}")
    print(f"   學習率: {learning_rate}")
    print(f"   訓練迭代: {num_iters}")
    print(f"   批次大小: {batch_size}")
    print(f"   訓練資料: {DATA_DIR}")
    print(f"   輸出目錄: {adapter_dir}")
    
    # 檢查訓練資料
    train_file = DATA_DIR / "train.jsonl"
    if not train_file.exists():
        print(f"\n❌ 錯誤: 找不到訓練資料 {train_file}")
        print("   請先執行 03_prepare_training_data.py")
        sys.exit(1)
    
    print(f"\n🚀 開始訓練...")
    print(f"   開始時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 60)
    
    # 使用新版 mlx_lm 命令格式
    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", model_name,
        "--train",
        "--data", str(DATA_DIR),
        "--adapter-path", str(adapter_dir),
        "--iters", str(num_iters),
        "--batch-size", str(batch_size),
        "--learning-rate", str(learning_rate),
        "--num-layers", "16",
        "--steps-per-eval", "25",
        "--steps-per-report", "10",
        "--save-every", "50",
        "--grad-checkpoint",
        "--seed", "42",
    ]
    
    print(f"\n執行命令:")
    print(" \\\n  ".join(cmd[:4]) + " \\\n  " + " \\\n  ".join(cmd[4:]))
    print("-" * 60)
    
    # 執行訓練
    try:
        process = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            check=True
        )
        
        print("-" * 60)
        print(f"\n✅ 訓練完成!")
        print(f"   結束時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"   Adapter 儲存位置: {adapter_dir}")
        
        # 列出生成的檔案
        print(f"\n📁 生成的檔案:")
        for f in adapter_dir.iterdir():
            size_mb = f.stat().st_size / 1024 / 1024
            print(f"   {f.name}: {size_mb:.2f} MB")
            
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 訓練失敗: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print(f"\n⚠️ 訓練被中斷")
        sys.exit(1)

if __name__ == "__main__":
    main()
