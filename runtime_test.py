#!/usr/bin/env python3
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info  # 重新请回“拣选工”
import time
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# --- 实验配置 ---
LOCAL_MODEL_PATH = "./Qwen" 
IMAGE_DIR = "./img"
SYSTEM_PROMPT_TEXT = "You are a helpful assistant that helps people find information. You need to strictly adhere to the specific demand of user. You only need to answer a number for each question. For example, if the question is 'what is the problem ID?', you only need to answer '1234' and nothing else."
USER_PROMPT_TEXT = "you are given a chart showing many information, please tell me what is the problem ID of P4_BRC."
start_resolution = 28
step = 28
num_levels = 200
RESOLUTION_LEVELS = [start_resolution + i * step for i in range(num_levels)]
WARMUP_RUNS = 2
INFERENCE_RUNS = 5

def run_inference_for_resolution(model, image_paths, resolution):
    """
    对给定的所有图片，在指定的分辨率下进行推理，并返回平均耗时。
    """
    print(f"\n--- [开始测试] 分辨率: {resolution}x{resolution} ---")
    
    # “大厨”已就位，并拿到了指定尺寸的“厨具”
    processor = AutoProcessor.from_pretrained(
        LOCAL_MODEL_PATH, 
        resized_height=resolution, 
        resized_width=resolution,
    )
    
    inference_times = []
    total_patches = 0

    for image_path in image_paths:
        try:
            # 1. 准备“原始配方”
            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT_TEXT,
                },
                {
                    "role": "user", 
                    "content": [
                        {"type": "image", "image": image_path, }, 
                        {"type": "text", "text": USER_PROMPT_TEXT}
                    ]
                }
            ]
            
            # --- [最终的、正确的处理流程] ---
            # 准备文本部分
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            # 2. “拣选工”出马，只从配方中提取出原始图像数据
            image_inputs, video_inputs = process_vision_info(messages)
            
            # --- [我们新增的打印逻辑 (已修正)] ---
            print("\n--- [Debug Checkpoint] ---")
            # 检查 image_inputs 列表是否包含图像对象
            if image_inputs and isinstance(image_inputs[0], Image.Image):
                # 取出第一张图片对应的 Pillow Image 对象
                image_object = image_inputs[0]
                # Pillow Image 对象的 .size 属性返回一个 (width, height) 元组
                width, height = image_object.size
                image_inputs[0] = image_object.resize((resolution, resolution))
                width, height = image_inputs[0].size
                print(f"process_vision_info 正确返回了一个 Pillow Image 对象。")
                print(f"在 process_vision_info 之后，图片大小为: {width}x{height}")
            else:
                print(f"image_inputs 列表为空或包含非预期的对象类型: {type(image_inputs[0]) if image_inputs else 'Empty'}")
            print("--- [Debug Checkpoint End] ---\n")
            # --- [打印逻辑结束] ---
            
            # 3. “大厨”接收明确的食材，进行烹饪
            inputs = processor(
                text=[text], 
                images=image_inputs, 
                videos=video_inputs, 
                padding=True, 
                return_tensors="pt"
            ).to(model.device)
            
            # 4. 精确计算令牌数
            # if total_patches == 0:
            #     patch_size = processor.image_processor.patch_size
            #     num_patches_h = inputs['pixel_values'].shape[2] // patch_size
            #     num_patches_w = inputs['pixel_values'].shape[3] // patch_size
            #     total_patches = num_patches_h * num_patches_w
            # --- [流程结束] ---

            # 预热
            for _ in range(WARMUP_RUNS):
                _ = model.generate(**inputs, max_new_tokens=1)

            # 正式计时推理
            current_image_times = []
            for _ in range(INFERENCE_RUNS):
                torch.cuda.synchronize()
                start_time = time.time()
                _ = model.generate(**inputs, max_new_tokens=64)
                torch.cuda.synchronize()
                end_time = time.time()
                current_image_times.append(end_time - start_time)
            
            avg_time_per_image = np.mean(current_image_times)
            inference_times.append(avg_time_per_image)
            
        except Exception as e:
            print(f"处理图片 {image_path} 时出错: {e}")
            import traceback
            traceback.print_exc() # 打印详细的错误栈
            continue
            
    if not inference_times:
        print("未能成功处理任何图片。")
        return None, None
        
    avg_total_time = np.mean(inference_times)
    print(f"--- [测试完成] 分辨率: {resolution}x{resolution} ---")
    # print(f"视觉令牌数 (精确): {total_patches}")
    print(f"平均推理耗时: {avg_total_time:.4f} 秒")
    print("-" * 40)
    
    return total_patches, avg_total_time

# ... main() 和 plot_results() 函数保持不变 ...
def plot_results(results):
    resolutions = [res for res, _, _ in results]
    avg_times = [t for _, _, t in results]
    patches = [p for _, p, _ in results]
    fig, ax1 = plt.subplots(figsize=(12, 7))
    color = 'tab:blue'
    ax1.set_xlabel(' (Height/Width in Pixels)', fontsize=12)
    ax1.set_ylabel('s', color=color, fontsize=12)
    ax1.plot(resolutions, avg_times, 'o-', color=color, label='time')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True)
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('token', color=color, fontsize=12)
    ax2.plot(resolutions, patches, 's--', color=color, label='tokens')
    ax2.tick_params(axis='y', labelcolor=color)
    fig.suptitle('VLM', fontsize=16, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("resolution_vs_performance.png")
    print("\n结果图表已保存 'resolution_vs_performance.png'")

def main():
    print("--- VLM 推理性能与图像分辨率的系统性测试 ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device.upper()}")
    print("\n[正在加载模型...]")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(LOCAL_MODEL_PATH, torch_dtype="auto", device_map="auto")
    print("模型加载成功！")
    image_paths = glob.glob(os.path.join(IMAGE_DIR, '*.[jJ][pP][gG]')) + \
                  glob.glob(os.path.join(IMAGE_DIR, '*.[jJ][pP][eE][gG]')) + \
                  glob.glob(os.path.join(IMAGE_DIR, '*.[pP][nN][gG]'))
    if not image_paths:
        print(f"错误: 在目录 '{IMAGE_DIR}' 中没有找到任何图片。请检查路径和图片格式。")
        return
    print(f"\n找到了 {len(image_paths)} 张测试图片。")
    results = []
    for res in RESOLUTION_LEVELS:
        num_patches, avg_time = run_inference_for_resolution(model, image_paths, res)
        if avg_time is not None:
            results.append((res, num_patches, avg_time))
    if results:
        print("\n--- [实验总结] ---")
        for res, patches, avg_time in results:
            print(f"分辨率: {res}x{res} | 令牌数: {patches} | 平均时间: {avg_time:.4f}s")
        plot_results(results)
    else:
        print("\n实验未能产生任何有效结果。")
    print("\n实验流程结束。")

if __name__ == "__main__":
    main()