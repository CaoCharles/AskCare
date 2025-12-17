#!/usr/bin/env python3
"""
01_download_dataset.py
下載中文醫療對話資料集

此腳本從 Hugging Face 下載中文醫療對話資料集
"""

import os
import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

# 設定路徑
PROJECT_ROOT = Path(__file__).parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

def main():
    print("=" * 50)
    print("Step 1: 下載中文醫療對話資料集")
    print("=" * 50)
    
    # 確保目錄存在
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # 確認 HF Token
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("⚠️  警告: 未設定 HF_TOKEN 環境變數")
        print("   請執行: export HF_TOKEN=your_token_here")
    
    print("\n📥 正在從 Hugging Face 下載中文醫療對話資料集...")
    print("   (這可能需要幾分鐘，取決於網路速度)\n")
    
    try:
        # 使用中文醫療對話資料集
        # ticoAg/Medical-Dialogue-System 有 Parquet 格式的中文資料
        print("嘗試載入 ticoAg/Medical-Dialogue-System...")
        
        try:
            dataset = load_dataset(
                "ticoAg/Medical-Dialogue-System",
                split="train"
            )
            dataset_name = "ticoAg/Medical-Dialogue-System"
        except Exception as e1:
            print(f"   無法載入 ticoAg: {e1}")
            print("   嘗試載入備用資料集 (shibing624/medical)...")
            
            # 備用: shibing624/medical
            try:
                dataset = load_dataset(
                    "shibing624/medical",
                    "finetune",
                    split="train"
                )
                dataset_name = "shibing624/medical"
            except Exception as e2:
                print(f"   無法載入 shibing624: {e2}")
                print("   嘗試載入 Toyhom/Chinese-medical-dialogue-data...")
                
                # 再備用: Toyhom/Chinese-medical-dialogue-data
                dataset = load_dataset(
                    "Toyhom/Chinese-medical-dialogue-data",
                    split="train"
                )
                dataset_name = "Toyhom/Chinese-medical-dialogue-data"
        
        print(f"✅ 成功載入資料集: {dataset_name}")
        print(f"   總樣本數: {len(dataset):,}")
        print(f"   欄位: {dataset.column_names}")
        
        # 儲存原始資料
        output_file = RAW_DATA_DIR / "medical_dialog_raw.jsonl"
        
        print(f"\n💾 正在儲存至 {output_file}...")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in tqdm(dataset, desc="儲存資料"):
                # 儲存原始格式
                json.dump(dict(item), f, ensure_ascii=False)
                f.write('\n')
        
        print(f"\n✅ 資料集下載完成!")
        print(f"   儲存位置: {output_file}")
        print(f"   檔案大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")
        
        # 顯示範例資料
        print("\n📋 資料範例 (前 2 筆):")
        print("-" * 40)
        for i, item in enumerate(dataset.select(range(min(2, len(dataset))))):
            print(f"\n【樣本 {i+1}】")
            for key, value in item.items():
                if isinstance(value, str):
                    display_value = value[:200] + "..." if len(value) > 200 else value
                else:
                    display_value = str(value)[:200]
                print(f"  {key}: {display_value}")
        
    except Exception as e:
        print(f"\n❌ 下載失敗: {e}")
        print("\n可能的解決方案:")
        print("1. 確認網路連線正常")
        print("2. 確認 HF_TOKEN 已正確設定")
        print("3. 嘗試: pip install datasets --upgrade")
        raise

if __name__ == "__main__":
    main()


