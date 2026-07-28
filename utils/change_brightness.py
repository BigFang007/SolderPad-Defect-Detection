#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Project : hanpan_defect
# @File    : change_brightness.py
# @Time    : 2026/7/28 16:05
# @Author  : huangxiaofang

"""

"""
import cv2
import numpy as np
import random
import os


def random_brightness(image, lower=-50, upper=50):
    """
    随机改变图像亮度 (在HSV空间的V通道操作)
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    brightness_shift = random.randint(lower, upper)
    hsv[:, :, 2] += brightness_shift
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def offline_brightness_augmentation(input_dir, output_dir, lower=-50, upper=50):
    """
    批量读取、增强并保存图片
    :param input_dir: 原始图片所在文件夹
    :param output_dir: 增强后图片保存的文件夹
    :param lower: 亮度减少的最大值
    :param upper: 亮度增加的最大值
    """
    # 1_tmp. 如果输出目录不存在，则创建
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出目录: {output_dir}")

    # 2_tmp. 获取所有支持格式的图片文件
    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_ext)]

    print(f"发现 {len(files)} 张图片，开始处理...")

    # 3. 遍历处理
    for filename in files:
        img_path = os.path.join(input_dir, filename)

        # 【打开文件】
        img = cv2.imread(img_path)
        if img is None:
            print(f"警告: 无法读取 {img_path}，跳过")
            continue

        # 【应用增强】
        aug_img = random_brightness(img, lower=lower, upper=upper)

        # 【保存文件】
        # name, ext = os.path.splitext(filename)
        # 在新文件名中加入亮度范围标识，方便区分
        # new_filename = f"{name}_bright{lower}_{upper}{ext}"
        save_path = os.path.join(output_dir, filename)

        cv2.imwrite(save_path, aug_img)

    print("✅ 所有图片处理完成！")

if __name__ == "__main__":
    hdz_data_inputpath = r"../data/tmp/1_tmp"
    hdz_data_outputpath = r"../data/train/1"
    offline_brightness_augmentation(hdz_data_inputpath, hdz_data_outputpath, -10, 30)
    hdz_data_inputpath = r"../data/tmp/2_tmp"
    hdz_data_outputpath = r"../data/train/2"
    offline_brightness_augmentation(hdz_data_inputpath, hdz_data_outputpath, -30, 10)
