#!/usr/bin/env python3
"""
03_prepare_training_data.py
準備訓練資料

將對話資料轉換為 MLX-LM 訓練格式，並分割為 train/valid/test
"""

import json
import random
import yaml
from pathlib import Path
from tqdm import tqdm

# 設定路徑
PROJECT_ROOT = Path(__file__).parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FINAL_DATA_DIR = PROJECT_ROOT / "data" / "final"
CONFIG_DIR = PROJECT_ROOT / "config"

def load_config():
    """載入訓練配置"""
    config_path = CONFIG_DIR / "training_config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def is_valid_conversation(item: dict, min_input_len: int = 5, min_output_len: int = 10) -> bool:
    """檢查對話是否有效"""
    # 檢查必要欄位
    if 'input' not in item or 'output' not in item:
        return False
    
    input_text = item.get('input', '') or ''
    output_text = item.get('output', '') or ''
    
    # 檢查長度
    if len(input_text) < min_input_len or len(output_text) < min_output_len:
        return False
    
    return True

def main():
    print("=" * 50)
    print("Step 3: 準備訓練資料")
    print("=" * 50)
    
    # 載入配置
    config = load_config()
    system_prompt = config.get('system_prompt', '').strip()
    max_samples = config['data'].get('max_samples', 10000)
    
    print(f"\n📋 配置:")
    print(f"   最大樣本數: {max_samples:,}")
    print(f"   系統提示詞長度: {len(system_prompt)} 字")
    
    # 確保目錄存在
    FINAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    input_file = PROCESSED_DATA_DIR / "medical_dialog_traditional.jsonl"
    
    if not input_file.exists():
        print(f"❌ 錯誤: 找不到輸入檔案 {input_file}")
        print("   請先執行 02_convert_to_traditional.py")
        return
    
    print(f"\n📖 讀取: {input_file}")
    
    # 處理資料
    all_conversations = []
    invalid_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="處理對話"):
            try:
                item = json.loads(line.strip())
                
                # 驗證對話
                if not is_valid_conversation(item):
                    invalid_count += 1
                    continue
                
                # 轉換為訓練格式
                # ticoAg 格式: {instruction, input, output, history}
                # MLX-LM 格式: {messages: [{role, content}, ...]}
                
                input_text = item.get('input', '')
                output_text = item.get('output', '')
                instruction = item.get('instruction', '')
                
                # 組合 user 訊息
                if instruction:
                    user_content = f"{instruction}\n\n{input_text}"
                else:
                    user_content = input_text
                
                conversation = {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": output_text}
                    ]
                }
                
                all_conversations.append(conversation)
                
                # 達到上限就停止
                if len(all_conversations) >= max_samples:
                    break
                    
            except json.JSONDecodeError:
                invalid_count += 1
                continue
    
    print(f"\n📊 處理結果:")
    print(f"   有效對話: {len(all_conversations):,}")
    print(f"   無效對話: {invalid_count:,}")
    
    # 隨機打亂
    random.seed(42)
    random.shuffle(all_conversations)
    
    # 分割資料集 (80/10/10)
    total = len(all_conversations)
    train_size = int(total * 0.8)
    valid_size = int(total * 0.1)
    
    train_data = all_conversations[:train_size]
    valid_data = all_conversations[train_size:train_size + valid_size]
    test_data = all_conversations[train_size + valid_size:]
    
    print(f"\n📦 資料分割:")
    print(f"   訓練集: {len(train_data):,}")
    print(f"   驗證集: {len(valid_data):,}")
    print(f"   測試集: {len(test_data):,}")
    
    # 儲存資料
    datasets = {
        "train.jsonl": train_data,
        "valid.jsonl": valid_data,
        "test.jsonl": test_data,
    }
    
    for filename, data in datasets.items():
        output_path = FINAL_DATA_DIR / filename
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in data:
                json.dump(item, f, ensure_ascii=False)
                f.write('\n')
        print(f"   ✅ 已儲存: {output_path}")
    
    # 顯示範例
    print("\n📋 訓練資料範例:")
    print("-" * 40)
    if train_data:
        sample = train_data[0]
        sample_str = json.dumps(sample, ensure_ascii=False, indent=2)
        if len(sample_str) > 800:
            print(sample_str[:800] + "\n...")
        else:
            print(sample_str)
    
    print("\n✅ 訓練資料準備完成!")

if __name__ == "__main__":
    main()
