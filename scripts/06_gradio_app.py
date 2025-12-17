#!/usr/bin/env python3
"""
06_gradio_app.py
互動式健康諮詢 Web 介面

使用 Gradio 建立使用者友善的聊天介面
"""

import os
import sys
from pathlib import Path
import gradio as gr

# 設定路徑
PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# 全域變數
model = None
tokenizer = None

# 系統提示詞
SYSTEM_PROMPT = """你是一位專業的健康諮詢助手。你的任務是以友善、專業的態度回答使用者的健康相關問題。

請注意：
1. 你提供的是一般性健康資訊，不是醫療診斷
2. 對於嚴重症狀，請建議使用者諮詢專業醫療人員
3. 不要提供具體的藥物劑量或處方建議
4. 回答要清晰、易懂，使用繁體中文"""

# 免責聲明
DISCLAIMER = """
⚠️ **重要聲明**

本系統為健康資訊輔助工具，僅提供一般性健康參考資訊。

• 本系統不是醫療診斷工具
• 本系統不提供處方或用藥建議
• 所有回應僅供參考，不構成醫療建議
• 如有身體不適，請立即諮詢專業醫療人員
• 緊急情況請撥打 119 或前往急診
"""

def load_model():
    """載入模型"""
    global model, tokenizer
    
    if model is not None:
        return True
    
    adapter_path = OUTPUT_DIR / "adapters"
    
    if not (adapter_path / "adapters.safetensors").exists():
        print("❌ 找不到 adapter 檔案")
        return False
    
    print("🔄 正在載入模型...")
    
    from mlx_lm import load
    
    model, tokenizer = load(
        "google/gemma-3-1b-it",
        adapter_path=str(adapter_path)
    )
    
    print("✅ 模型載入完成!")
    return True

def chat(message, history):
    """處理聊天訊息"""
    global model, tokenizer
    
    if model is None:
        if not load_model():
            return "❌ 模型載入失敗，請確認已執行訓練腳本"
    
    from mlx_lm import generate
    
    # 建構對話歷史
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    for h in history:
        messages.append({"role": "user", "content": h[0]})
        if h[1]:
            messages.append({"role": "assistant", "content": h[1]})
    
    messages.append({"role": "user", "content": message})
    
    # 建構提示詞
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
        max_tokens=512,
        verbose=False
    )
    
    return response

def create_app():
    """建立 Gradio 應用"""
    
    with gr.Blocks(
        title="AskCare 健康諮詢助手"
    ) as app:
        
        gr.Markdown("""
        # 🏥 AskCare 健康諮詢助手
        
        基於 Gemma 3 1B + LoRA 微調的繁體中文健康諮詢系統
        """)
        
        gr.Markdown(DISCLAIMER)
        
        chatbot = gr.ChatInterface(
            fn=chat,
            examples=[
                "我最近常常頭痛，應該怎麼辦？",
                "晚上睡不好覺，有什麼改善的方法嗎？",
                "感冒了，喉嚨痛，需要看醫生嗎？",
                "腸胃不舒服，吃什麼比較好？",
                "如何增強免疫力？",
            ],
            title="",
        )
        
        gr.Markdown("""
        ---
        **技術資訊**
        - 基礎模型：Google Gemma 3 1B Instruct
        - 微調方法：LoRA (Low-Rank Adaptation)
        - 訓練資料：中文醫療對話資料集
        - 推論框架：Apple MLX
        """)
    
    return app

def main():
    print("=" * 60)
    print("Step 6: 啟動 Gradio Web 介面")
    print("=" * 60)
    
    # 預先載入模型
    print("\n📥 預先載入模型...")
    if not load_model():
        print("❌ 模型載入失敗")
        sys.exit(1)
    
    # 建立並啟動應用
    app = create_app()
    
    print("\n🚀 啟動 Web 介面...")
    print("   請在瀏覽器中開啟顯示的 URL")
    print("-" * 60)
    
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )

if __name__ == "__main__":
    main()
