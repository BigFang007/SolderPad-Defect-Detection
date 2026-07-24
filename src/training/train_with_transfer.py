#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Project : pytorch_pro
# @File    : train_notransfer.py
# @Time    : 2026/7/8 10:56
# @Author  : huangxiaofang

"""

"""

import os
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import  torchvision
from torchvision.transforms import v2
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, WeightedRandomSampler


class EarlyStopping:
    """
    早停机制类
    """

    def __init__(self, patience=7, min_delta=0.0001, mode='min', save_path='best_model.pth'):
        """
        Args:
            patience (int): 允许指标不改善的连续 Epoch 数
            min_delta (float): 只有当改善幅度大于 min_delta 时才视为有效改善
            mode (str): 'min' (适用于 Loss) 或 'max' (适用于 Accuracy)
            save_path (str): 最佳模型保存路径
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.save_path = save_path

        self.counter = 0
        self.best_score = None
        self.early_stop = False

        # 根据模式确定比较方向
        if mode == 'min':
            self.is_better = lambda current, best: current < best - min_delta
        elif mode == 'max':
            self.is_better = lambda current, best: current > best + min_delta
        else:
            raise ValueError("mode 必须是 'min' 或 'max'")

    def __call__(self, score, model):
        """
        每个 Epoch 结束后调用，传入当前的验证指标和模型
        """
        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(model)
        elif self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0  # 有改善，重置计数器
            # self._save_checkpoint(model)
        else:
            self.counter += 1  # 无改善，计数器 +1
            print(f"[EarlyStopping] 验证指标未改善 ({self.counter}/{self.patience})")
            if self.counter >= self.patience:
                print(f"[EarlyStopping] 连续 {self.patience} 个 Epoch 未改善，触发早停！")
                self.early_stop = True

    def _save_checkpoint(self, model):
        """保存当前最佳模型"""
        print(f"[EarlyStopping] 验证指标改善，保存最佳模型到 {self.save_path}")
        torch.save(model.state_dict(), self.save_path)

os.environ['OMP_NUM_THREADS'] = '4'  # 强制指定为 4 个线程

def plot_all_model_curves(model_names, model_train_loss, model_val_loss, model_train_acc, model_val_acc, save_path="../models/train_with_transfer/all_curves_epoch50_patience5.png", figsize=(16, 12)):
    plt.rcParams['font.size'] = 15        # 基础默认字号
    plt.rcParams['axes.titlesize'] = 18    # 子图标题字号
    plt.rcParams['axes.labelsize'] = 15    # x/y轴标签字号
    plt.rcParams['xtick.labelsize'] = 15   # x轴刻度数字大小
    plt.rcParams['ytick.labelsize'] = 15   # y轴刻度数字大小
    plt.rcParams['legend.fontsize'] = 15   # 图例文字大小
    # 配色：给每个模型分配固定颜色，可自行修改
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    color_map = {model: col for model, col in zip(model_names, colors)}

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ax1, ax2 = axes[0]
    ax3, ax4 = axes[1]

    # 遍历每个模型画曲线
    for idx, model in enumerate(model_names):
        # 1. 左上：Train Loss
        ax1.plot(model_train_loss[idx], color=color_map[model], label=model, linewidth=2)
        # 2. 右上：Val Loss
        ax2.plot(model_val_loss[idx], color=color_map[model], label=model, linewidth=2)
        # 3. 左下：Train Acc
        ax3.plot(model_train_acc[idx], color=color_map[model], label=model, linewidth=2)
        # 4. 右下：Val Acc
        line = ax4.plot(model_val_acc[idx], color=color_map[model], label=model, linewidth=2)[0]

        # ========== 核心：在验证集准确率图上标记峰值 ==========
        val_acc_list = np.array(model_val_acc[idx])
        max_acc = val_acc_list.max()
        max_epoch_idx = val_acc_list.argmax()

        # 画圆点标记最高点
        ax4.scatter(max_epoch_idx, max_acc, color=line.get_color(), s=60, zorder=5)
        # 文字标注最大值和轮次
        ax4.annotate(
            f"{max_acc:.2f}\nE{max_epoch_idx}",
            xy=(max_epoch_idx, max_acc),
            xytext=(6, 6),  # 文字偏移量
            textcoords="offset points",
            fontsize=12,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7)
        )

    # ========== 统一设置每张子图属性 ==========
    # 左上 Train Loss
    ax1.set_title("Train Loss Curve", fontsize=14)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right")


    # 右上 Val Loss
    ax2.set_title("Validation Loss Curve", fontsize=14)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right")


    # 左下 Train Accuracy
    ax3.set_title("Train Accuracy Curve", fontsize=14)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Accuracy (%)")
    ax3.legend()
    ax3.grid(alpha=0.3)
    ax3.legend(loc="lower right")


    # 右下 Val Accuracy
    ax4.set_title("Validation Accuracy Curve", fontsize=14)
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Accuracy (%)")
    ax4.legend()
    ax4.grid(alpha=0.3)
    ax4.legend(loc="lower right")


    # 紧凑布局，防止文字重叠
    plt.tight_layout()
    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

def models_init(model_names, num_classes=7, transfer=False):
    """
    接收任意数量的模型名称，返回一个生成器，依次生成修改好分类头的模型实例。
        model_names: 模型列表，如 "vgg16", "resnet34", "mobilenet_v2"
        num_classes: 目标分类数
        transfer: 是否使用迁移学习,默认False
    """
    # 支持的模型映射字典
    model_registry = {
        "vgg16": torchvision.models.vgg16,
        "googlenet": torchvision.models.googlenet,
        "resnet34": torchvision.models.resnet34,
        "resnet50": torchvision.models.resnet50,
        "mobilenet": torchvision.models.mobilenet_v2,
        "shufflenet": torchvision.models.shufflenetv2,
    }
    weights_mapping = {
        "vgg16": torchvision.models.VGG16_Weights.DEFAULT,
        "resnet34": torchvision.models.ResNet34_Weights.DEFAULT,
        "resnet50": torchvision.models.ResNet50_Weights.DEFAULT,
        "mobilenet": torchvision.models.MobileNet_V2_Weights.DEFAULT,
        "googlenet": torchvision.models.GoogLeNet_Weights.DEFAULT,
        "shufflenet": torchvision.models.ShuffleNet_V2_X1_0_Weights.DEFAULT,
    }
    for name in model_names:
        name_lower = name.lower()
        # 1. 检查模型是否在注册表中
        if name_lower not in model_registry:
            print(f"[WARN]: 模型 '{name}' 暂不支持，已跳过。")
            continue
        weights = weights_mapping.get(name_lower) if transfer else None
        model = model_registry[name_lower](weights=weights)
        # 修改分类头
        if transfer and num_classes != 1000:
            # 1. 冻结特征提取层（可选，视需求而定）
            # for param in model.features.parameters():
            #     param.requires_grad = False

            # 2. 针对不同模型结构，精准替换分类头
            if name_lower == "vgg16":
                in_features = model.classifier[6].in_features
                model.classifier[6] = nn.Linear(in_features, num_classes)

            elif name_lower in ["resnet34", "resnet50"]:
                in_features = model.fc.in_features
                model.fc = nn.Linear(in_features, num_classes)

            elif name_lower == "mobilenet":
                in_features = model.classifier[1].in_features
                model.classifier[1] = nn.Linear(in_features, num_classes)

            elif name_lower == "googlenet":
                # GoogLeNet 的主分类器是 aux3.fc
                in_features = model.fc.in_features
                model.fc = nn.Linear(in_features, num_classes)
                # 顺便把辅助分类器也替换掉，防止报错---其实官方已经把辅助头关了,这里没意义
                if hasattr(model, 'aux1') and model.aux1 is not None:
                    model.aux1.fc = nn.Linear(1024, num_classes)
                if hasattr(model, 'aux2') and model.aux2 is not None:
                    model.aux2.fc = nn.Linear(1024, num_classes)

            elif name_lower == "shufflenet":
                in_features = model.fc.in_features
                model.fc = nn.Linear(in_features, num_classes)
        # 使用 yield 生成模型，实现惰性加载
        yield name, model

def draw_acc_loss(acc_list, loss_list, base_model_name, mode='train'):
    _, (ax1, ax2) = plt.subplots(2, 1)
    if acc_list is not None:
        ax1.plot(acc_list, label='accuracy', color='blue')
        ax1.set_title('Accuracy')
        ax1.set_ylabel('accuracy(%)')
        ax1.set_xlabel('epoch')
    if loss_list is not None:
        ax2.plot(loss_list, label='loss', color='red')
        ax2.set_title('Loss')
        ax2.set_ylabel('loss')
        ax2.set_xlabel('epoch')

    plt.tight_layout()
    plt.savefig(f'../models/train_notransfer_loss_acc/{base_model_name}_{mode}.png')

def process_log(base_model_name,epoch,epochs,loss,acc,num_class,class_samples,class_correct,mode='train'):
    print(f"\n{base_model_name} {mode} [{epoch + 1}/{epochs}] Loss: {loss:.4f}, Acc: {acc:.2%}")
    print(f"Class-wise {mode} Accuracy:")
    for c in range(num_class):
        if class_samples[c] > 0:
            print(f"Class {c}: {class_correct[c] / class_samples[c]:.2%}")
        else:
            print(f"Class {c}: No samples")

if __name__ == '__main__':
    # 前处理--加载数据、在线随机增强
    train_path = r'../../data/train'
    val_path = r'../../data/val'
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    transform = v2.Compose([
        v2.Resize((224, 224)),
        # 可以考虑一系列数据增强操作
        # v2.RandomEqualize(p=0.5),  # 增强：随机均衡化
        # v2.RandomHorizontalFlip(p=0.1),  # 增强：随机水平翻转
        # v2.RandomRotation(5),  # 增强：随机旋转15度
        # # v2.RandomVerticalFlip(p=0.1),  # 增强：随机垂直翻转
        # 其他增强操作可以按需打开，比如：
        # v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        # v2.RandomAffine(degrees=10, translate=(0.train, 0.train), scale=(0.8, train.2), shear=10),
        # v2.RandomPerspective(distortion_scale=0.5, p=0.train),
        # v2.RandomPosterize(bits=4, p=0.train),
        # v2.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
        # v2.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0)),
        v2.ToImage(),
        # scale=True会对像素值/255进行归一化
        v2.ToDtype(torch.float32,scale=True),
        # 这个RGB均值和标准差是imagenet数据集的,成了行业标杆,用它准没错
        v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    train_dataset = torchvision.datasets.ImageFolder(train_path, transform=transform)
    val_dataset = torchvision.datasets.ImageFolder(val_path, transform=transform)

    batch_size = 64
    num_class = 7
    epochs = 50
    isLoad = False
    isWeight = True
    lr = 0.0001


    # 类别平衡系数--用于加权随机采样数据加载、损失计算
    if isWeight:
        all_labels = train_dataset.targets
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(all_labels),
            y=all_labels
        )
        sample_weights = class_weights[all_labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,  # 每个样本的抽样概率权重
            num_samples=len(sample_weights),  # 一个 Epoch 抽取的样本总数，通常等于数据集大小
            replacement=True  # 必须为 True，允许少数类样本被重复抽取
        )
        #  WeightedRandomSampler 本身已经处理了随机抽样，不需要再shuffle
        # train_loader = DataLoader(train_dataset,batch_size=batch_size,sampler=sampler,shuffle=False,num_workers=4,pin_memory=True,prefetch_factor=2)
    # else:
    #     train_loader = DataLoader(train_dataset, batch_size=batch_size,shuffle=True,num_workers=4,pin_memory=True,prefetch_factor=2)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,prefetch_factor=2)

    val_loader = DataLoader(val_dataset, batch_size=batch_size,num_workers=4,pin_memory=True,prefetch_factor=2,shuffle=True)

    # 加载vgg16, googlenet, resnet34, resnet50, mobilenet、shufflenet模型--无预训练,修改分类数量
    model_names = ["vgg16", "resnet34", "resnet50", "mobilenet", "googlenet"]
    # model_names = ["googlenet"]
    models = models_init(model_names,transfer=True)
    # models = models_init("googlenet")
    models_train_loss = []
    models_train_acc = []
    models_val_loss = []
    models_val_acc = []

    for base_model_name, base_model in models:
    # base_model = torchvision.models.vgg16(num_classes=num_class)
    # base_model_name = "vgg16"
        base_model.to(device)
        if isWeight:
            loss_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
            loss_function = nn.CrossEntropyLoss(weight=loss_weights)
        else:
            loss_function = nn.CrossEntropyLoss()
        # loss_function = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(base_model.parameters(), lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.1)

        # 是否断点续训--接着上次训练最好结果继续训练
        if isLoad and os.path.exists(f'../models/train_with_transfer/{base_model_name}.pth'):
            print(f'加载初始权重best.pt')
            checkpoint = torch.load(f'../models/train_with_transfer/{base_model_name}.pth')  # 加载权重
            base_model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_dict'])
            best_val_acc = checkpoint['best_val_acc']
            best_val_loss = checkpoint['best_val_loss']
            print(f'上次验证损失={best_val_loss:.4f}，验证acc={best_val_acc:.2%}')

        total_train_loss = []
        total_train_acc = []
        total_val_loss = []
        total_val_acc = []
        best_val_loss = np.inf
        best_val_acc = 0.0

        early_stopping = EarlyStopping(patience=10, mode='max', save_path=f'../models/train_with_transfer/{base_model_name}.pth')

        for epoch in range(epochs):
            # train训练阶段
            train_loss = train_correct = train_samples = 0
            train_class_correct = [0] * num_class
            train_class_samples = [0] * num_class
            base_model.train()
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                output = base_model(images)
                # googelnet输出包含辅助头
                if isinstance(output, tuple):
                    main_output, aux_output_1, aux_output_2 = output

                    # 分别计算三个头的损失
                    loss_main = loss_function(main_output, labels)
                    loss_aux1 = loss_function(aux_output_1, labels)
                    loss_aux2 = loss_function(aux_output_2, labels)

                    # 按照 GoogLeNet 官方策略加权合并总损失
                    loss = loss_main + 0.3 * loss_aux1 + 0.3 * loss_aux2
                else:
                    # 兼容没有辅助头的情况
                    loss = loss_function(output, labels)
                # if isinstance(output, tuple):
                #     output = output[0]
                # loss = loss_function(output, labels)        #返回的是bs内平均loss
                loss.backward()
                optimizer.step()
                # 统计整体loss、acc
                train_samples += images.size(0)
                train_loss += loss.item() * images.size(0)
                pred = torch.argmax(output, 1)
                train_correct += (pred == labels).sum().item()
                #统计每个类别的acc
                for c in range(num_class):
                    train_class_correct[c] += ((pred == labels) & (labels == c)).sum().item()
                    train_class_samples[c] += (labels == c).sum().item()
            process_log(base_model_name, epoch, epochs, train_loss/train_samples, train_correct / train_samples, num_class, train_class_samples, train_class_correct)
            total_train_loss.append(train_loss / train_samples)
            total_train_acc.append(train_correct / train_samples)

            # val验证阶段
            base_model.eval()
            val_loss = val_correct = val_samples = 0
            val_class_correct = [0] * num_class
            val_class_samples = [0] * num_class
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    output = base_model(images)
                    # googelnet输出包含辅助头
                    if isinstance(output, tuple):
                        main_output, aux_output_1, aux_output_2 = output

                        # 分别计算三个头的损失
                        loss_main = loss_function(main_output, labels)
                        loss_aux1 = loss_function(aux_output_1, labels)
                        loss_aux2 = loss_function(aux_output_2, labels)

                        # 按照 GoogLeNet 官方策略加权合并总损失
                        loss = loss_main + 0.3 * loss_aux1 + 0.3 * loss_aux2
                    else:
                        # 兼容没有辅助头的情况
                        loss = loss_function(output, labels)
                    # if isinstance(output, tuple):
                    #     output = output[0]
                    # loss = loss_function(output, labels)
                    val_samples += images.size(0)
                    val_loss += loss.item() * images.size(0)
                    pred = torch.argmax(output, 1)
                    val_correct += (pred == labels).sum().item()
                    for c in range(num_class):
                        val_class_correct[c] += ((pred == labels) & (labels == c)).sum().item()
                        val_class_samples[c] += (labels == c).sum().item()
                process_log(base_model_name, epoch, epochs, val_loss/val_samples, val_correct / val_samples, num_class, val_class_samples,val_class_correct,'val')
                total_val_loss.append(val_loss / val_samples)
                total_val_acc.append(val_correct / val_samples)

            # 更新学习率
            scheduler.step()  # 阶梯学习率

            # 最佳权重保存(暂时先按照准确率为标准来吧)
            if val_correct / val_samples > best_val_acc:
                best_val_acc = val_correct / val_samples
                best_val_loss = val_loss / val_samples
                checkpoint = {
                    'epoch': epoch,
                    'best_val_acc': best_val_acc,
                    'best_val_loss': best_val_loss,
                    'state_dict': base_model.state_dict(),
                    'optimizer_dict': optimizer.state_dict(),
                    'scheduler_dict': scheduler.state_dict()
                }
                torch.save(checkpoint, f"../models/train_with_transfer/{base_model_name}.pth")
                print(f"\n✨ Saving Best Model (Acc: {best_val_acc:.2%}, Loss: {best_val_loss:.4f})")

            # ========== 核心：触发早停检查 ==========
            early_stopping(val_correct / val_samples, base_model)

            # 如果触发了早停，直接跳出整个训练循环
            if early_stopping.early_stop:
                break
        # 绘图
        # draw_acc_loss(total_train_acc,total_train_loss,base_model_name)
        # draw_acc_loss(total_val_acc,total_val_loss, base_model_name,mode="val")
        models_train_loss.append(total_train_loss)
        models_train_acc.append(total_train_acc)
        models_val_loss.append(total_val_loss)
        models_val_acc.append(total_val_acc)

    # 绘图
    plot_all_model_curves(model_names, models_train_loss, models_val_loss, models_train_acc, models_val_acc)