import os
import random
import shutil
from PIL import Image, ImageOps


# ==========================================
# 1. 欠采样 (Undersampling)
# ==========================================
def undersample_images(src_dir, dst_dir, target_count):
    """
    从源文件夹中随机抽取 target_count 张图片，复制到目标文件夹。
    :param src_dir: 原始图片文件夹路径
    :param dst_dir: 欠采样后保存的文件夹路径
    :param target_count: 目标保留的图片数量
    """
    os.makedirs(dst_dir, exist_ok=True)
    all_files = [f for f in os.listdir(src_dir) if f.endswith(('.jpg', '.png', '.jpeg', 'bmp'))]

    # 如果原始数量小于目标数量，则全部保留
    if len(all_files) <= target_count:
        print(f"[欠采样] {src_dir} 样本数({len(all_files)}) <= 目标数({target_count})，无需处理。")
        return

    # 随机抽取
    selected_files = random.sample(all_files, target_count)

    # 复制选中的图片
    for file_name in selected_files:
        shutil.copy(os.path.join(src_dir, file_name), os.path.join(dst_dir, file_name))

    print(f"[欠采样完成] {src_dir} 已缩减至 {len(selected_files)} 张，保存至 {dst_dir}")


# ==========================================
# 2. 过采样 (Oversampling with Augmentation)
# ==========================================
def augment_and_save(img, save_path):
    """
    对单张图片进行随机旋转、裁剪、缩放，并保存。
    """
    # 随机旋转 (-15 到 15度)
    angle = random.randint(-15, 15)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False)

    # 随机裁剪 (保留 80% - 100% 的面积)
    w, h = img.size
    crop_ratio = random.uniform(0.8, 1.0)
    new_w, new_h = int(w * crop_ratio), int(h * crop_ratio)
    left = random.randint(0, w - new_w)
    top = random.randint(0, h - new_h)
    img = img.crop((left, top, left + new_w, top + new_h))

    # 随机缩放 (0.8x 到 1.2x)
    scale = random.uniform(0.8, 1.2)
    img = img.resize((int(new_w * scale), int(new_h * scale)), Image.LANCZOS)

    img.save(save_path)


def oversample_images(src_dir, dst_dir, target_count):
    """
    对源文件夹中的图片进行增强，直到达到 target_count 张。
    :param src_dir: 原始稀缺缺陷图片文件夹路径
    :param dst_dir: 增强后保存的文件夹路径
    :param target_count: 目标扩充到的数量
    """
    os.makedirs(dst_dir, exist_ok=True)
    all_files = [f for f in os.listdir(src_dir) if f.endswith(('.jpg', '.png', '.jpeg', 'bmp'))]

    if not all_files:
        print(f"[过采样] {src_dir} 中没有找到图片！")
        return

    # 1. 先把原始图片全部复制过去
    for file_name in all_files:
        shutil.copy(os.path.join(src_dir, file_name), os.path.join(dst_dir, f"orig_{file_name}"))

    current_count = len(all_files)
    generated_count = 0

    # 2. 循环生成增强图片，直到达到目标数量
    while current_count < target_count:
        src_file = random.choice(all_files)
        img_path = os.path.join(src_dir, src_file)

        try:
            img = Image.open(img_path)
            save_name = f"aug_{generated_count}_{src_file}"
            save_path = os.path.join(dst_dir, save_name)

            augment_and_save(img, save_path)

            current_count += 1
            generated_count += 1
        except Exception as e:
            print(f"处理 {src_file} 时出错: {e}")

    print(f"[过采样完成] {src_dir} 已扩充至 {current_count} 张，保存至 {dst_dir}")


# ==========================================
# 3. 运行示例
# ==========================================
if __name__ == "__main__":
    undersample_images("../data/tmp/train/0", "../data/train/0", target_count=1600)
    oversample_images("../data/tmp/train/1", "../data/train/1", target_count=600)
    oversample_images("../data/tmp/train/2", "../data/train/2", target_count=600)
    oversample_images("../data/tmp/train/3", "../data/train/3", target_count=200)
    oversample_images("../data/tmp/train/4", "../data/train/4", target_count=50)
    oversample_images("../data/tmp/train/5", "../data/train/5", target_count=100)
    oversample_images("../data/tmp/train/6", "../data/train/test6", target_count=50)