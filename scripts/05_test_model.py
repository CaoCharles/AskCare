#!/usr/bin/env python3
"""
05_test_model.py
測試微調後的健康諮詢模型

使用 LoRA adapter 進行推論測試
"""

import sys
from pathlib import Path

# 設定路徑
PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"

def main():
    print("=" * 60)
    print("Step 5: 模型測試")
    print("=" * 60)
    
    # 檢查 adapter
    adapter_path = OUTPUT_DIR / "adapters"
    adapter_file = adapter_path / "adapters.safetensors"
    
    if not adapter_file.exists():
        print(f"❌ 錯誤: 找不到 adapter 檔案 {adapter_file}")
        print("   請先執行 04_train_model.py")
        sys.exit(1)
    
    print(f"\n📁 Adapter 路徑: {adapter_path}")
    print(f"   檔案大小: {adapter_file.stat().st_size / 1024 / 1024:.2f} MB")
    
    # 載入模型
    print("\n🔄 正在載入模型...")
    
    from mlx_lm import load, generate
    
    model, tokenizer = load(
        "google/gemma-3-1b-it",
        adapter_path=str(adapter_path)
    )
    
    print("✅ 模型載入完成!")
    
    # 系統提示詞
    system_prompt = """你是一位專業的健康諮詢助手。你的任務是以友善、專業的態度回答使用者的健康相關問題。

請注意：
1. 你提供的是一般性健康資訊，不是醫療診斷
2. 對於嚴重症狀，請建議使用者諮詢專業醫療人員
3. 不要提供具體的藥物劑量或處方建議
4. 回答要清晰、易懂，使用繁體中文"""

    # 測試問題
    test_questions = [
        "我最近常常頭痛，應該怎麼辦？",
        "晚上睡不好覺，有什麼改善的方法嗎？",
        "感冒了，喉嚨痛，需要看醫生嗎？",
    ]
    
    print("\n" + "=" * 60)
    print("📋 測試結果")
    print("=" * 60)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n【問題 {i}】{question}")
        print("-" * 40)
        
        # 建構提示詞
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # 生成回應
        response = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=256,
            verbose=False
        )
        
        print(f"【回答】{response}")
    
    print("\n" + "=" * 60)
    print("✅ 測試完成!")
    print("=" * 60)

if __name__ == "__main__":
    main()
