#!/usr/bin/env python3
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import time
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches # 用于创建自定义图例

# --- 1. 实验配置 ---
LOCAL_MODEL_PATH = "./Qwen" 
IMAGE_PATH = "./img/pic.png"
PROMPT_TEXT = "you are given a chart showing many information, please tell me what is the problem ID of P4_BRC."
SYSTEM_PROMPT = "You are a helpful assistant that helps people find information. You need to strictly adhere to the specific demand of user. You only need to answer a number for each question. For example, if the question is 'what is the problem ID?', you only need to answer '1234' and nothing else."
EXPECTED_ANSWER = "1504" # <-- [新增] 标准答案

# 定义要测试的裁剪比例范围
# 从 0.0 到 0.99，步长为 0.01
PRUNING_RATIOS_TO_TEST = [p / 100.0 for p in range(100)] 

# 为了结果稳定，对每个比例重复推理的次数
WARMUP_RUNS = 2
INFERENCE_RUNS = 5

def run_single_ratio_test(model, processor, inputs, pruning_ratio):
    """
    对给定的输入，在指定的裁剪比例下进行多次推理，并返回平均耗时和正确性。
    """
    if pruning_ratio is None:
        print(f"\n--- [正在测试] 裁剪比例: 无裁剪 (Baseline) ---")
    else:
        print(f"\n--- [正在测试] 裁剪比例: {pruning_ratio:.2f} ({int(pruning_ratio*100)}%) ---")
    
    # 预热 (Warm-up)
    for _ in range(WARMUP_RUNS):
        _ = model.generate(**inputs, max_new_tokens=1, image_token_pruning_ratio=pruning_ratio)

    # 正式计时推理
    inference_times = []
    model_response = ""
    is_correct = False

    for i in range(INFERENCE_RUNS):
        torch.cuda.synchronize()
        start_time = time.time()
        
        generated_ids = model.generate(
            **inputs, 
            max_new_tokens=64,
            image_token_pruning_ratio=pruning_ratio
        )
        
        torch.cuda.synchronize()
        end_time = time.time()
        inference_times.append(end_time - start_time)
        
        # [新增] 只在最后一次推理时解码并检查答案，以节省时间
        if i == INFERENCE_RUNS - 1:
            generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            model_response = output_text[0].strip() # 使用 .strip() 移除可能的前后空格
            
            # 检验正确性
            if model_response == EXPECTED_ANSWER:
                is_correct = True

    avg_time = np.mean(inference_times)
    status = "正确" if is_correct else "错误"
    print(f"模型回答: '{model_response}', 正确性: {status}")
    print(f"平均推理耗时: {avg_time:.4f} 秒")
    
    return avg_time, is_correct

def plot_results(results):
    """使用matplotlib绘制结果图表，并根据正确性着色"""
    ratios = [r * 100 for r, _, _ in results] # 转换为百分比
    avg_times = [t for _, t, _ in results]
    correctness = [c for _, _, c in results]
    
    # 根据正确性确定颜色
    colors = ['green' if c else 'red' for c in correctness]

    plt.figure(figsize=(15, 8))
    
    # 绘制一条半透明的连接线来显示趋势
    plt.plot(ratios, avg_times, '-', color='dodgerblue', alpha=0.5)
    # 使用散点图，并根据正确性为每个点着色
    plt.scatter(ratios, avg_times, c=colors, s=50, zorder=5)
    
    plt.title('time vs pruning ratio', fontsize=16, fontweight='bold')
    plt.xlabel('pruning ratio (%)', fontsize=12)
    plt.ylabel('time (s)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # [新增] 创建自定义图例来解释颜色
    green_patch = mpatches.Patch(color='green', label='true')
    red_patch = mpatches.Patch(color='red', label='wrong')
    time_line, = plt.plot([], [], color='dodgerblue', label='avg time')
    
    plt.legend(handles=[time_line, green_patch, red_patch])
    
    plt.tight_layout()
    plt.savefig("pruning_effectiveness.png")
    print("\n结果图表已保存为 'pruning_effectiveness.png'")

def main():
    """
    主函数，负责加载模型并组织整个实验流程。
    """
    print("--- 图像令牌裁剪对模型效能影响的系统性测试 ---")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device.upper()}")
    
    print("\n[正在加载模型和处理器...]")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        LOCAL_MODEL_PATH, torch_dtype="auto", device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(LOCAL_MODEL_PATH)
    print("模型和处理器加载成功！")
    
    print("\n[正在准备标准输入...]")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": IMAGE_PATH},
            {"type": "text", "text": PROMPT_TEXT},
        ]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(device)
    print("标准输入准备完成！")

    results = []
    # 首先测试一次无裁剪的情况
    baseline_time, baseline_correct = run_single_ratio_test(model, processor, inputs, None)
    results.append((0.0, baseline_time, baseline_correct))

    # 循环测试所有定义的裁剪比例
    for ratio in PRUNING_RATIOS_TO_TEST:
        if ratio == 0.0: continue
        avg_time, is_correct = run_single_ratio_test(model, processor, inputs, ratio)
        results.append((ratio, avg_time, is_correct))

    if results:
        print("\n\n--- [实验总结] ---")
        for ratio, avg_time, is_correct in results:
            status = "成功" if is_correct else "失败"
            print(f"裁剪比例: {ratio:.2f} ({int(ratio*100)}%) | 平均时间: {avg_time:.4f}s | 正确性: {status}")
        plot_results(results)
    else:
        print("\n实验未能产生任何有效结果。")

    print("\n实验流程结束。")

if __name__ == "__main__":
    main()