#!/usr/bin/env python3
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import time
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import matplotlib.patches as mpatches # 用于创建图例

# --- 实验配置 ---
LOCAL_MODEL_PATH = "./Qwen" 
IMAGE_DIR = "./img"
SYSTEM_PROMPT_TEXT = "You are a helpful assistant that helps people find information. You need to strictly adhere to the specific demand of user. You only need to answer a number for each question. For example, if the question is 'what is the problem ID?', you only need to answer '1234' and nothing else."
USER_PROMPT_TEXT = "you are given a chart showing many information, please tell me what is the problem ID of P4_BRC."
EXPECTED_ANSWER = "1504" # <-- 标准答案

# 分辨率测试范围
start_resolution = 28
step = 28
num_levels = 200
RESOLUTION_LEVELS = [start_resolution + i * step for i in range(num_levels)]
WARMUP_RUNS = 2
INFERENCE_RUNS = 3

def run_inference_for_resolution(model, processor_path, image_paths, resolution):
    """
    对给定的所有图片，在指定的分辨率下进行推理，并返回平均耗时和正确性。
    """
    print(f"\n--- [开始测试] 分辨率: {resolution}x{resolution} ---")
    
    processor = AutoProcessor.from_pretrained(
        processor_path, 
        resized_height=resolution, 
        resized_width=resolution,
    )
    
    inference_times = []
    total_patches = 0
    is_group_correct = True # <-- 新增：正确性标记，默认为True

    for image_path in image_paths:
        try:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_TEXT},
                {"role": "user", "content": [
                    {"type": "image", "image": image_path}, 
                    {"type": "text", "text": USER_PROMPT_TEXT}
                ]}
            ]
            
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            
            image_inputs[0] = image_inputs[0].resize((resolution, resolution))
            width, height = image_inputs[0].size
            print(f"在 process_vision_info 之后，图片大小为: {width}x{height}")
            
            
            inputs = processor(
                text=[text], images=image_inputs, videos=video_inputs, 
                padding=True, return_tensors="pt"
            ).to(model.device)
            
            # 预热
            for _ in range(WARMUP_RUNS):
                _ = model.generate(**inputs, max_new_tokens=1)

            # 正式计时推理
            current_image_times = []
            model_response = ""
            for i in range(INFERENCE_RUNS):
                torch.cuda.synchronize()
                start_time = time.time()
                generated_ids = model.generate(**inputs, max_new_tokens=64)
                torch.cuda.synchronize()
                end_time = time.time()
                current_image_times.append(end_time - start_time)
                
                # 只在最后一次推理时解码并检查答案
                if i == INFERENCE_RUNS - 1:
                    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
                    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    model_response = output_text[0].strip()

            # --- [新增] 正确性检验 ---
            if model_response != EXPECTED_ANSWER:
                print(f"  - 错误! 图片: {os.path.basename(image_path)}, 模型回答: '{model_response}', 期望回答: '{EXPECTED_ANSWER}'")
                is_group_correct = False # 只要有一个错误，整个组就标记为失败
            else:
                print(f"  - 正确. 图片: {os.path.basename(image_path)}, 模型回答: '{model_response}'")

            avg_time_per_image = np.mean(current_image_times)
            inference_times.append(avg_time_per_image)
            
        except Exception as e:
            print(f"处理图片 {image_path} 时出错: {e}")
            is_group_correct = False # 出错也算失败
            continue
            
    if not inference_times:
        return None, None, False
        
    avg_total_time = np.mean(inference_times)
    group_status = "成功" if is_group_correct else "失败"
    print(f"--- [测试完成] 分辨率: {resolution}x{resolution} ---")
    print(f"平均推理耗时: {avg_total_time:.4f} 秒")
    print(f"本组正确性: {group_status}")
    print("-" * 40)
    
    return total_patches, avg_total_time, is_group_correct

def plot_results(results):
    """使用matplotlib绘制结果图表，并根据正确性着色"""
    if not results:
        print("没有可供绘制的结果。")
        return
        
    resolutions = [r[0] for r in results]
    patches = [r[1] for r in results]
    avg_times = [r[2] for r in results]
    correctness = [r[3] for r in results]
    
    # 根据正确性确定颜色
    colors = ['green' if c else 'red' for c in correctness]

    fig, ax1 = plt.subplots(figsize=(14, 8))

    # 绘制推理时间曲线和散点
    color = 'tab:blue'
    ax1.set_xlabel('(Height/Width in Pixels)', fontsize=12)
    ax1.set_ylabel('time', color=color, fontsize=12)
    ax1.plot(resolutions, avg_times, '-', color=color, alpha=0.5) # 连接线
    ax1.scatter(resolutions, avg_times, c=colors, s=80, zorder=5) # 根据正确性着色的点
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True)

    # 创建第二个Y轴，共享X轴，用于显示令牌数
    ax2 = ax1.twinx()
    color = 'tab:orange'
    ax2.set_ylabel('token', color=color, fontsize=12)
    ax2.plot(resolutions, patches, 's--', color=color, label='token', alpha=0.7)
    ax2.tick_params(axis='y', labelcolor=color)

    # 创建自定义图例
    green_patch = mpatches.Patch(color='green', label='correct')
    red_patch = mpatches.Patch(color='red', label='wrong')
    time_line, = ax1.plot([], [], color='tab:blue', label='avg time')
    token_line, = ax2.plot([], [], 's--', color='tab:orange', label='token')
    
    # 将所有图例合并到一个框中
    ax1.legend(handles=[time_line, token_line, green_patch, red_patch], loc='upper left')

    fig.suptitle('VLM', fontsize=16, fontweight='bold')
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    plt.savefig("resolution_vs_effectiveness.png")
    print("\n结果图表已保存为 'resolution_vs_effectiveness.png'")

def main():
    print("--- VLM 效能 (时间 & 正确性) 系统性测试 ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device.upper()}")
    print("\n[正在加载模型...]")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(LOCAL_MODEL_PATH, torch_dtype="auto", device_map="auto")
    print("模型加载成功！")
    
    image_paths = glob.glob(os.path.join(IMAGE_DIR, '*.[jJ][pP][gG]')) + \
                  glob.glob(os.path.join(IMAGE_DIR, '*.[jJ][pP][eE][gG]')) + \
                  glob.glob(os.path.join(IMAGE_DIR, '*.[pP][nN][gG]'))
    if not image_paths:
        print(f"错误: 在目录 '{IMAGE_DIR}' 中没有找到任何图片。")
        return
    print(f"\n找到了 {len(image_paths)} 张测试图片。")
    
    results = []
    for res in RESOLUTION_LEVELS:
        num_patches, avg_time, is_correct = run_inference_for_resolution(model, LOCAL_MODEL_PATH, image_paths, res)
        if avg_time is not None:
            results.append((res, num_patches, avg_time, is_correct))
            
    if results:
        print("\n--- [实验总结] ---")
        for res, patches, avg_time, is_correct in results:
            status = "成功" if is_correct else "失败"
            print(f"分辨率: {res}x{res} | 令牌数: {patches} | 平均时间: {avg_time:.4f}s | 正确性: {status}")
        plot_results(results)
    else:
        print("\n实验未能产生任何有效结果。")
    print("\n实验流程结束。")

if __name__ == "__main__":
    main()