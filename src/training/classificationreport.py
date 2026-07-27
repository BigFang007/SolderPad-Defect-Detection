#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Project : hanpan_defect
# @File    : classificationreport.py
# @Time    : 2026/7/26 07:02
# @Author  : huangxiaofang

"""

"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.pyplot import ylabel, title
from sklearn.metrics import classification_report,accuracy_score
from math import pi
import numpy as np


class ClassificationReportGenerator:
    """
    一个用于生成专业级分类报告的工具类，包含数据表格和多种可视化图表。
    """

    def __init__(self, y_true, y_pred, target_names=None):
        """
        初始化报告生成器。

        参数:
        - y_true: 真实标签列表
        - y_pred: 预测标签列表
        - target_names: 类别名称列表，如 ['猫', '狗', '鸟']
        """
        self.y_true = y_true
        self.y_pred = y_pred
        self.target_names = target_names

        # 1. 生成结构化数据报告
        self.report_dict = classification_report(
            y_true, y_pred,
            target_names=target_names,
            output_dict=True,
            zero_division=0  # 防止除零错误
        )
        self.report_df = pd.DataFrame(self.report_dict).transpose()

        # 2. 提取用于可视化的核心指标
        # 如果提供了类别名，就按类别名筛选；否则自动从数据中获取
        class_labels = target_names if target_names else sorted(set(y_true))
        self.metrics_df = self.report_df.loc[class_labels, ['precision', 'recall', 'f1-score']]

    def plot_bar(self, save_path="./"):
        """绘制分组柱状图，对比各类别的指标。"""
        # plt.figure(figsize=(10, 6))
        title = 'Classification Performance Show'
        self.metrics_df.plot(kind='bar', rot=0, title=title, figsize=(10, 6), ylabel='score', ylim=(0, 1.1), legend=('lower right'))
        # plt.ylabel('score')
        # plt.ylim(0, 1.1)
        # plt.legend(loc='lower right')
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(f'{save_path}{title.replace(" ", "_")}.png')
        # plt.show()

    def plot_heatmap(self, save_path="./"):
        """绘制热力图，直观展示指标高低。"""
        plt.figure(figsize=(8, 6))
        title = "Classification Metrics Heatmap"
        sns.heatmap(self.metrics_df, annot=True, cmap='Blues', vmin=0, vmax=1, fmt=".2f")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(f'{save_path}{title.replace(" ", "_")}.png')
        # plt.show()

    def plot_radar(self, save_path="./"):
        """绘制雷达图，综合评估模型在各指标上的平衡性。"""
        categories = self.metrics_df.columns.tolist()
        N = len(categories)
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]  # 闭合图形

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        ax.set_theta_offset(pi / 2)
        ax.set_theta_direction(-1)

        # 为每个类别绘制一条线
        for idx, row in self.metrics_df.iterrows():
            values = row.values.flatten().tolist()
            values += values[:1]  # 闭合图形
            ax.plot(angles, values, linewidth=2, linestyle='solid', label=idx)
            ax.fill(angles, values, alpha=0.1)

        plt.xticks(angles[:-1], categories)
        ax.set_rlabel_position(30)
        plt.yticks([0.2, 0.4, 0.6, 0.8, 1.0], ["0.2", "0.4", "0.6", "0.8", "1.0"], color="grey", size=12)
        plt.ylim(0, 1)

        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        title = "Classification Performance Radar Chart"
        plt.title(title, y=1.1, size=16)
        plt.tight_layout()
        plt.savefig(f'{save_path}{title.replace(" ", "_")}.png')
        # plt.show()

    def show_interactive_report(self):
        """
        在Jupyter Notebook中显示交互式报告。
        需要安装 ipywidgets: pip install ipywidgets
        """
        try:
            import ipywidgets as widgets
            from IPython.display import display

            # 创建输出区域
            output = widgets.Output()

            # 默认显示带颜色渐变的表格
            with output:
                display(self.report_df.style.background_gradient(cmap='Blues'))

            # 创建下拉菜单
            chart_type = widgets.Dropdown(
                options=['数据表格', '柱状图', '热力图', '雷达图'],
                description='选择视图:',
            )

            # 定义切换逻辑
            def on_change(change):
                with output:
                    output.clear_output()
                    if change['new'] == '数据表格':
                        display(self.report_df.style.background_gradient(cmap='Blues'))
                    elif change['new'] == '柱状图':
                        self.plot_bar()
                    elif change['new'] == '热力图':
                        self.plot_heatmap()
                    elif change['new'] == '雷达图':
                        self.plot_radar()

            chart_type.observe(on_change, names='value')

            # 显示组件
            display(widgets.VBox([chart_type, output]))

        except ImportError:
            print("未安装 ipywidgets。请运行 `pip install ipywidgets` 以启用交互式报告。")
            print("正在显示默认数据表格...")
            display(self.report_df)

class MetricsTracker:
    def __init__(self, target_names):
        """
        初始化追踪器
        :param target_names: 类别名称列表，如 ['猫', '狗', '鸟']
        """
        self.target_names = target_names
        # 初始化历史记录字典
        self.history = {
            'epoch': [],
            'overall_precision': [], 'overall_recall': [], 'overall_f1': [],
        }
        # 为每个类别初始化记录列表
        for name in target_names:
            self.history[f'{name}_precision'] = []
            self.history[f'{name}_recall'] = []
            self.history[f'{name}_f1'] = []

    def update(self, epoch, y_true, y_pred):
        """
        每个 Epoch 结束时调用，计算并记录当前轮次的指标
        """
        self.history['epoch'].append(epoch)

        # 1. 计算整体指标 (使用 weighted avg)
        report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0, target_names=self.target_names)
        self.history['overall_precision'].append(report_dict['weighted avg']['precision'])
        self.history['overall_recall'].append(report_dict['weighted avg']['recall'])
        self.history['overall_f1'].append(report_dict['weighted avg']['f1-score'])

        # 2. 计算每个类别的指标
        for name in self.target_names:
            self.history[f'{name}_precision'].append(report_dict[name]['precision'])
            self.history[f'{name}_recall'].append(report_dict[name]['recall'])
            self.history[f'{name}_f1'].append(report_dict[name]['f1-score'])

    def plot_training_curves(self, save_path):
        """
        绘制随 Epoch 变化的趋势图（包含整体与各类别）
        """
        metrics = ['precision', 'recall', 'f1']
        metric_titles = ['Precision Trend', 'Recall Trend', 'F1-Score Trend']

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        epochs = self.history['epoch']

        # 定义颜色映射，整体用粗黑线，类别用不同颜色的细线
        colors = plt.cm.tab10.colors

        for idx, metric in enumerate(metrics):
            ax = axes[idx]

            # 绘制整体指标 (加粗黑线)
            overall_key = f'overall_{metric}'
            ax.plot(epochs, self.history[overall_key], color='black', linewidth=3,
                    label='Overall (Weighted)', marker='o', markersize=4)

            # 绘制每个类别的指标
            for i, name in enumerate(self.target_names):
                class_key = f'{name}_{metric}'
                ax.plot(epochs, self.history[class_key], color=colors[i],
                        linestyle='--', linewidth=1.5, label=name)

            # 图表美化
            ax.set_title(metric_titles[idx], fontsize=14)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel(metric.capitalize(), fontsize=12)
            ax.set_ylim(0, 1.05)
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.legend(loc='lower right', fontsize=9)

        plt.tight_layout()
        plt.savefig(f'{save_path}training_metrics_trend.png', dpi=150)
        plt.show()
if '__main__' == __name__:
    # # 1. 准备数据
    # y_true = [0, 1, 2, 0, 1, 2, 0, 1, 2, 2, 1, 0]
    # y_pred = [0, 1, 2, 2, 1, 0, 0, 2, 2, 2, 1, 0]
    # class_names = ['A', 'B', 'C']
    #
    # # 2. 创建报告生成器
    # report_gen = ClassificationReportGenerator(y_true, y_pred, target_names=class_names)
    #
    # # 3. 生成你想要的报告
    # # 查看详细的DataFrame数据
    # print(report_gen.report_df)
    #
    # # 绘制柱状图
    # report_gen.plot_bar(save_path=r"../src/models/train_with_transfer/")
    #
    # # 绘制热力图
    # report_gen.plot_heatmap(save_path=r"../src/models/train_with_transfer/")
    #
    # # 绘制雷达图
    # report_gen.plot_radar(save_path=r"../src/models/train_with_transfer/")
    #
    # # 在Jupyter中启动交互式报告（推荐）
    # # report_gen.show_interactive_report()

    class_names = ['0','1','2']

    # 初始化追踪器
    tracker = MetricsTracker(target_names=class_names)

    print("开始模拟训练过程...")
    # 模拟 10 个 Epoch
    for epoch in range(1, 11):
        # 模拟真实标签 (100个样本)
        y_true = np.random.randint(0, 3, size=100)

        # 模拟预测标签 (随着 epoch 增加，预测准确率逐渐提高)
        # 这里用简单的概率模拟模型变好的过程
        noise_level = max(0.1, 1.0 - epoch * 0.1)
        y_pred = np.where(np.random.rand(100) > noise_level, y_true, np.random.randint(0, 3, size=100))

        # 【关键步骤】将当前 Epoch 的结果喂给追踪器
        tracker.update(epoch, y_true, y_pred)
        print(f"Epoch {epoch}/10 记录完成")

    print("\n模拟结束，开始绘制趋势图...")
    # 【关键步骤】一键生成 P, R, F1 趋势图
    tracker.plot_training_curves(save_path=r'../models/train_with_transfer/')