#!/usr/bin/env python3
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import time

def main():
    """
    这是一个完整的函数，用于加载Qwen2.5-VL模型并执行一次推理。
    """
    print("--- 欢迎使用 Qwen2.5-VL 模型推理脚本 ---")
    
    # --- [1/5] 环境检查与设备选择 ---
    print("\n--- [1/5] 正在检查环境和设备... ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"检测到可用设备: {device.upper()}")
    if not torch.cuda.is_available():
        print("警告: 未检测到CUDA GPU，推理将会在CPU上进行，速度会非常慢。")

    # --- [2/5] 加载模型和处理器 ---
    # 首次运行时，会自动从Hugging Face Hub下载模型文件（约6GB），请耐心等待。
    # 后续运行会直接从本地缓存加载。
    print("\n--- [2/5] 正在加载模型和处理器 (首次运行需要下载模型)... ---")
    local_model_path = "./Qwen"  # 如果您已经下载了模型，可以指定本地路径
    try:
        start_time = time.time()
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            local_model_path,
            torch_dtype="auto",
            device_map="auto"  # 自动将模型分配到所有可用的GPU上
        )
        print(f"模型加载成功！耗时: {time.time() - start_time:.2f} 秒。")

        processor = AutoProcessor.from_pretrained(local_model_path)
        print("处理器加载成功！")

    except Exception as e:
        print(f"错误: 模型或处理器加载失败。请检查您的网络连接或Hugging Face缓存。")
        print(f"具体错误信息: {e}")
        return # 加载失败，直接退出程序

    # --- [3/5] 准备输入数据 ---
    # 您可以在这里修改为您想测试的图片URL和问题。
    print("\n--- [3/5] 正在准备输入数据... ---")
    image_path = "./img/pic.png"
    prompt_text = "you are given a chart showing many information, please tell me what is the problem ID of P4_BRC."
    
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant that helps people find information. You need to strictly adhere to the specific demand of user. You only need to answer a number for each question. For example, if the question is 'what is the problem ID?', you only need to answer '1234' and nothing else.",
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    print(f"输入图片path: {image_path}")
    print(f"输入问题: {prompt_text}")

    # --- [4/5] 预处理并执行推理 ---
    print("\n--- [4/5] 正在进行模型推理... ---")
    # 准备输入
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    inputs = inputs.to(device)

    # 执行推理
    start_time = time.time()
    PRUNING_RATIO = 0.1  # <-- [我们的修改] 设置裁剪比例
    generated_ids = model.generate(
        **inputs, 
        max_new_tokens=512, 
        image_token_pruning_ratio=PRUNING_RATIO  # <-- 在这里传入裁剪比例！
    )
    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    print(f"推理完成！耗时: {time.time() - start_time:.2f} 秒。")

    # --- [5/5] 显示输出结果 ---
    print("\n--- [5/5] 模型输出结果 ---")
    print("="*30)
    print(output_text[0])
    print("="*30)
    print("\n脚本执行完毕。")

if __name__ == "__main__":
    main()
