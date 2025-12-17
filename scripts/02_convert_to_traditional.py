#!/usr/bin/env python3
"""
02_convert_to_traditional.py
將簡體中文轉換為繁體中文

使用 OpenCC 進行簡繁轉換，並套用醫療術語對照表
"""

import json
from pathlib import Path
from opencc import OpenCC
from tqdm import tqdm

# 設定路徑
PROJECT_ROOT = Path(__file__).parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# 醫療術語對照表 (簡體 -> 繁體台灣用語)
MEDICAL_TERMS_MAP = {
    # 疾病名稱
    "艾滋病": "愛滋病",
    "艾滋": "愛滋",
    "乙肝": "B型肝炎",
    "甲肝": "A型肝炎",
    "丙肝": "C型肝炎",
    "糖尿病并发症": "糖尿病併發症",
    "并发症": "併發症",
    "老年痴呆": "阿茲海默症",
    "痴呆症": "失智症",
    
    # 藥物相關
    "阿司匹林": "阿斯匹靈",
    "布洛芬": "布洛芬",
    "胰岛素": "胰島素",
    "抗生素": "抗生素",
    
    # 檢查項目
    "B超": "超音波",
    "彩超": "彩色超音波",
    "CT": "電腦斷層",
    "核磁共振": "核磁共振",
    "血常规": "血液常規檢查",
    "尿常规": "尿液常規檢查",
    
    # 醫療場所
    "急诊室": "急診室",
    "门诊": "門診",
    "住院部": "住院部",
    "ICU": "加護病房",
    
    # 症狀描述
    "发烧": "發燒",
    "发热": "發燒",
    "头疼": "頭痛",
    "头痛": "頭痛",
    "肚子疼": "肚子痛",
    "拉肚子": "腹瀉",
    "便秘": "便秘",
    "失眠": "失眠",
    "恶心": "噁心",
    "呕吐": "嘔吐",
    "咳嗽": "咳嗽",
    "胸闷": "胸悶",
    "心悸": "心悸",
    
    # 身體部位
    "胃": "胃",
    "肝脏": "肝臟",
    "肾脏": "腎臟",
    "心脏": "心臟",
    "肺": "肺",
}

def convert_text(text: str, cc: OpenCC) -> str:
    """轉換單一文本"""
    if text is None:
        return None
    
    # 先用 OpenCC 進行基礎轉換
    converted = cc.convert(text)
    
    # 套用醫療術語對照表
    for simplified, traditional in MEDICAL_TERMS_MAP.items():
        converted = converted.replace(simplified, traditional)
    
    return converted

def main():
    print("=" * 50)
    print("Step 2: 簡繁轉換")
    print("=" * 50)
    
    # 確保目錄存在
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # 初始化 OpenCC (s2twp: 簡體到繁體台灣，含詞彙轉換)
    cc = OpenCC('s2twp')
    
    input_file = RAW_DATA_DIR / "medical_dialog_raw.jsonl"
    output_file = PROCESSED_DATA_DIR / "medical_dialog_traditional.jsonl"
    
    if not input_file.exists():
        print(f"❌ 錯誤: 找不到輸入檔案 {input_file}")
        print("   請先執行 01_download_dataset.py")
        return
    
    print(f"\n📖 讀取: {input_file}")
    print(f"📝 輸出: {output_file}")
    print(f"\n🔄 開始簡繁轉換...")
    
    # 統計資訊
    total_count = 0
    converted_count = 0
    
    # 先計算總行數
    with open(input_file, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
    
    print(f"   總共 {total_lines:,} 筆資料")
    
    # 為了加快處理速度，只處理前 N 筆資料
    MAX_SAMPLES = 20000  # 足夠訓練使用
    print(f"   將處理前 {MAX_SAMPLES:,} 筆資料進行轉換\n")
    
    with open(input_file, 'r', encoding='utf-8') as fin, \
         open(output_file, 'w', encoding='utf-8') as fout:
        
        for line in tqdm(fin, total=min(total_lines, MAX_SAMPLES), desc="轉換中"):
            if total_count >= MAX_SAMPLES:
                break
            
            total_count += 1
            
            try:
                item = json.loads(line.strip())
                
                # 轉換 ticoAg 格式的欄位
                # 欄位: instruction, input, output, history
                if 'instruction' in item and item['instruction']:
                    item['instruction'] = convert_text(item['instruction'], cc)
                
                if 'input' in item and item['input']:
                    item['input'] = convert_text(item['input'], cc)
                
                if 'output' in item and item['output']:
                    item['output'] = convert_text(item['output'], cc)
                
                if 'history' in item and item['history']:
                    # history 可能是巢狀結構，直接設為 None 或跳過
                    # 因為我們不需要 history 欄位進行訓練
                    item['history'] = None
                
                # 為了相容舊格式，也處理其他可能的欄位
                if 'description' in item:
                    item['description'] = convert_text(item['description'], cc)
                
                if 'utterances' in item:
                    item['utterances'] = [
                        convert_text(utt, cc) for utt in item['utterances']
                    ]
                
                json.dump(item, fout, ensure_ascii=False)
                fout.write('\n')
                converted_count += 1
                
            except json.JSONDecodeError as e:
                print(f"\n⚠️  跳過無效 JSON (行 {total_count}): {e}")
                continue
    
    print(f"\n✅ 簡繁轉換完成!")
    print(f"   處理筆數: {converted_count:,} / {total_count:,}")
    print(f"   輸出檔案: {output_file}")
    print(f"   檔案大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")
    
    # 顯示轉換範例
    print("\n📋 轉換範例:")
    print("-" * 40)
    with open(output_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 2:
                break
            item = json.loads(line)
            print(f"\n【樣本 {i+1}】")
            if 'input' in item:
                inp = item.get('input', '')
                print(f"  輸入: {inp[:100]}..." if len(inp) > 100 else f"  輸入: {inp}")
            if 'output' in item:
                out = item.get('output', '')
                print(f"  輸出: {out[:100]}..." if len(out) > 100 else f"  輸出: {out}")

if __name__ == "__main__":
    main()

