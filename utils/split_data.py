import os
import shutil
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder

def split_and_archive_dataset(src_dir, dest_dir, train_ratio=0.8, random_state=42):
    """
    将源数据集按 8:1:1 划分，并归档到指定目录
    """
    # train. 获取原始数据集的文件路径和标签
    dataset = ImageFolder(root=src_dir)
    all_files = [dataset.samples[i][0] for i in range(len(dataset))]  # 所有文件绝对路径
    all_labels = [dataset.samples[i][1] for i in range(len(dataset))]  # 标签索引
    class_names = dataset.classes  # 获取类别名称 (如 ['cat', 'dog'])

    # 2. 两阶段分层抽样划分索引 (8:1:1)
    indices = np.arange(len(all_files))

    # 第一步：分出 80% 训练集，剩余 20% 作为临时集
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.2, stratify=all_labels, random_state=random_state
    )
    # 第二步：将临时集对半分，得到 10% 验证集和 10% 测试集
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, stratify=np.array(all_labels)[temp_idx], random_state=random_state
    )

    # 3. 构建目标目录并复制文件
    subsets = {
        'train': train_idx,
        'val': val_idx,
        'test': test_idx
    }

    for subset_name, subset_indices in subsets.items():
        print(f"正在处理 {subset_name} 集...")
        for idx in subset_indices:
            src_path = all_files[idx]
            label_idx = all_labels[idx]
            class_name = class_names[label_idx]

            # 构建目标路径: dest_dir/train/cat/xxx.jpg
            target_dir = os.path.join(dest_dir, subset_name, class_name)
            os.makedirs(target_dir, exist_ok=True)  # 自动创建不存在的目录

            dst_path = os.path.join(target_dir, os.path.basename(src_path))
            shutil.copy2(src_path, dst_path)  # 复制文件并保留元数据

    print(f"✅ 数据集划分并归档完成！目标目录: {dest_dir}")


# ================= 使用示例 =================
if __name__ == "__main__":
    SOURCE_DIR = r"../data/processed/"  # 替换为你的原始数据集路径
    DEST_DIR = r"../data/tmp"  # 替换为你想存放的新数据集路径

    split_and_archive_dataset(SOURCE_DIR, DEST_DIR)

