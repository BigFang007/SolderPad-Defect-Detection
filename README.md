# SolderPad-Defect-Detection焊盘缺陷检测
检测焊接机器人焊接情况
## 1. 预处理

### 1.1 数据分析

分析原始样本数据,总结缺陷特点,详见下表.  
该样本数据存在以下问题:
- 类别分布不平衡:引线残留、焊点偏位等缺陷类型样本数量严重不足,可能导致漏检、过拟合问题
- 正负样本比例失调:正负样本比例接近1:2,负样本过多(OK类别),可能导致模型决策边界向少数类（缺陷）压缩，造成缺陷检出率低，且模型对缺陷类别的预测置信度普遍偏低
- 分类混乱:类名含义不明、类别内部混杂着其他类别样本,可能导致特征空间混淆，模型难以学习到具有区分度的特征，表现为损失下降困难或验证集精度无法提升
- 样本质量差:过曝、过暗、模糊图像很多,样本特征不明显,特征多样性差

### 1.2 数据预处理

按以下步骤对样本进行数据预处理:
- 初步清洗数据:
  - 使用dataset_deduplicator脚本对样本去重(md5移除437个重复图像、phash+ssim移除407个相似图像)
  - 制定缺陷图谱标准,重新审核标签
  - 人工剔除模棱两可的样本、合并相似类别、重归类  
- 完成初步数据清洗后,并按照80%:10%:10%比例将数据划分为train、val、test集,得到样本数据,详见下表
- 针对train数据集进行数据增强:
  - 对负样本进行欠采样
  - 对引线未压扁、引线脱离、引线残留类别等正样本进行过采样,采用旋转、裁剪、调色等数据增强手段增加样本数量
  - 由于本项目训练样本数据来源特殊,假设训练样本的分布与真实样本分布一致且稳定,引线未压扁、引线脱离、引线残留出现概率低符合真实情况,样本数量不均衡导致神经网络对类别分布具有先验信息,对于预测并不是坏事.所以没有矫枉过正,盲目增加少概率事件的样本数量

样本展示:   

![data](./docs/data.png)

## 2. 模型基线选择
超参数设置:batch_siz=64、epochs=10、lr=0.0001、StepLR.step_size=2、optimizer=Adam、loss_fn=CE、loss_weight

### 2.1 无预训练--随机初始化权重  
  - 随机初始化权重,模型vgg16, resnet34, resnet50, mobilenet, googlenet的loss、acc随epoch变化如下:
  - 结论:googlenet和resnet34位列前茅,收敛快、准确率高,训练集和验证集的准确率差距较小,泛化能力高

![无预训练全模型的loss/acc更新图像](./docs/all_models_notransfer_epoch10.png)
### 2.2 使用预训练权重  
  - 加入早停机制,patience=5
  - 模型vgg16, resnet34, resnet50, mobilenet, googlenet的loss、acc随epoch变化如下:
  - 结论:
    - 迁移学习显著提升了性能：与之前的随机初始化训练相比，所有模型的收敛速度都大幅加快，且最终准确率普遍提升到了 85% 以上,说明预训练权重提取的通用特征对此任务非常有效 
    - resnet34 是综合最优模型：在验证集上达到了最高准确率（约 94%），且收敛最快、最稳定 
    - googlenet 的优势不再明显：虽然比无预训练时好很多，但在有预训练权重的情况下，其表现（约 90%）反而不如 ResNet 系列和 VGG16
      - 尝试分析原因:没有使用预训练权重时利用了辅助头机制辅助梯度传递,而使用预训练权重时torchvision库讲辅助头设为none;且googlenet网络特性是结构复杂但深度浅,特征抽象能力可能较于resnet34差
      
![预训练全模型的loss/acc更新图像](./docs/all_models_with_transfer_epoch50_patience5.png)
### 2.3 对最优模型resnet34进一步微调
- 微调策略对比与选型：通过对比“冻结骨干网络”与“部分解冻微调”策略，观察各模型损失与准确率随 Epoch 的变化曲线发现，完全冻结骨干网络的效果欠佳。最终确定“部分解冻（解冻 Layer3、Layer4 及 FC 层）”为最佳策略，该策略既能有效捕捉任务特征，又能显著减少计算量。同时，训练曲线显示模型存在过拟合风险，需在后续优化中重点关注。  
![resnet34微调](docs/resnet_epoch50_patience5_4models.png)
- 分类别性能细化评估：针对最优模型 resnet34_unfreeze_layer34fc，细化评估了各分类别的 F1-Score、Precision（精确率）与 Recall（召回率）指标。结果显示，多数类别的综合指标均在 0.93 以上，整体性能表现优秀；但小样本类别（XH1、CX）的识别准确率相对偏低，是当前模型的主要短板。
![resnet34_unfreeze_layer34fc指标](docs/resnet34_unfreeze_layer34fc_training_metrics_trend.png)

## 3. 数据增强
### 3.1 在线数据增强
为防止过拟合、提高模型的泛化能力,同时解决样本数据不平衡问题,针对train训练集做数据增强,对比效果与评价如下表格所示.综合考量,自动化增强不仅能有效降低过拟合,对于验证集准确率还有一定提升,最终选用它作为在线增强方式
![在线数据增强效果对比](docs/data_transform_1.png)
<div align="center">
               <img src="docs/data_transform_2.png" alt="在线数据增强效果对比2" width="50%" >
</div>

### 3.2 离线数据增强
- 绘制并分析混淆矩阵
  - 对于OK类,模型倾向于把“正常品”误认为是“缺陷品”（特别是 HDZ 和 XH3）。这通常是因为 OK 类包含了各种形态，其中一些边缘情况与缺陷品长得像。这是一个“保守”的策略（宁可错杀，不可放过），在工业质检中通常是可以接受的。
  - HDZ和XH3是容易混淆的一对(人之常情,毕竟我都分不太清....)
![混淆矩阵](docs/resnet34_unfreeze_layer34fc_Confusion_Matrix_Heatmap.png)
- 针对HDZ和XH3,前者图像整体过曝,后者图像整体过暗,针对性做亮度随机调整,得到的混淆矩阵如下,OK类的漏检率降低
![混淆矩阵2](docs/resnet34_unfreeze_layer34fc_Confusion_Matrix_Heatmap_2.png)
## 4. 模型优化
从学习率初始化、优化器、学习率调度器、注意力机制、损失函数、模型层数等方面对模型进行探索优化,下表记录了探索过程.  
- 表格说明:
  - 初始配置:batch_siz=64、epochs=50、patience=5、lr=0.0001、scheduler=StepLR(step_size=2)、optimizer=Adam、loss_fn=CE、loss_weight
  - 表格中的val集acc为3次执行结果的平均值
  - 每类探索都基于上类探索最优配置进行   

![模型优化过程记录](docs/resnet34_optim_process.png)
- 最后得到的最优解对应混淆矩阵和模型F1、PR指标如下所示:
![混淆矩阵](docs/resnet34_unfreeze_layer34fc_optim_Confusion_Matrix_Heatmap.png)
![评价指标](docs/resnet34_unfreeze_layer34fc_optim_training_metrics_trend.png)

## 5. 测试与结论
### 5.1 测试
选取验证集最高准确率（96.15%和95.67%）对应的权重进行测试，最终 Test Acc 达到 94%(94.95%、93.99%)。具体表现分析如下：
- 整体性能稳健：模型在多数类别上表现优异，OK、PW、XH2、CW等类别几乎实现零误判
- 模型泛化能力优秀: Val 与 Test 仅存在约 2% 的微小落差，未见明显过拟合
- 小样本瓶颈: 模型在XH1类别漏检率高,主要受限于样本稀缺。后续可以通过针对性数据增强或重采样策略进行优化
- 相似特征混淆：HDZ 与 XH3 因视觉纹理相似（均为斑驳状）存在少量互扰。建议针对这两类的易错样本进行人工复核，以区分是标注噪声还是特征提取不足，从而指导后续迭代
<div align="center">
    <img src="docs/test_9615.png" alt="test9615" width="50%">
    <img src="docs/test9615_Confusion_Matrix_Heatmap.png" alt="test9615_Confusion_Matrix_Heatmap" width="45%" height="45%">
    <img src="docs/test_9567.png" alt="test9567" width="50%">
    <img src="docs/test9567_Confusion_Matrix_Heatmap.png" alt="test9567_Confusion_Matrix_Heatmap" width="45%" height="45%">
</div>

### 5.2 结论
本项目最终确定的最优训练配置为: batch_siz=64、epochs=50、patience=5、lr=0.001、scheduler=CosineAnnealingLR、optimizer=AdamW、loss_fn=balanced focal loss、attention=CBAM

在该配置下，模型在测试集上取得了 94% 的准确率，具备良好的泛化能力与实用价值