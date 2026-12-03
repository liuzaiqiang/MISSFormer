import argparse
import logging
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import DiceLoss
from torchvision import transforms
from utils import test_single_volume
from synapse_online_eval import OnlineTopN, atomic_checkpoint, append_csv
from run_metadata import write_json, model_counts
from torch.nn import functional as F

def trainer_synapse(args, model, snapshot_path):
    from datasets.dataset_synapse import Synapse_dataset, RandomGenerator
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    # max_iterations = args.max_iterations

    x_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    y_transforms = transforms.ToTensor()

    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train",img_size=args.img_size,
                               norm_x_transform = x_transforms, norm_y_transform = y_transforms)

    print("The length of train set is: {}".format(len(db_train)))
    #-------------------------
    
    #-----------------------
    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    # 保留作者使用的随机梯度下降优化器及momentum=0.9、weight_decay=0.0001；优化器绑定模型注册参数并在后续每个batch调用step。学习率的实际值由train.py的条件缩放和本文件的多项式调度共同决定，不应仅记录Shell中请求的初始值。
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    writer = SummaryWriter(snapshot_path + '/log')
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)  # max_epoch = max_iterations // len(trainloader) + 1
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    # 记录真正创建的优化器、DataLoader和模型参数量；不对模型进行额外前向或反向计算。
    details = {
        "model": model.__class__.__name__, "model_parameters": model_counts(model),
        "optimizer": optimizer.__class__.__name__,
        "optimizer_param_groups": [{key: value for key, value in group.items() if key != "params"}
                                   for group in optimizer.param_groups],
        "loss": {"cross_entropy_weight": 0.4, "dice_weight": 0.6},
        "lr_schedule": {"type": "polynomial", "power": 0.9, "initial_lr": base_lr,
                        "requested_lr": args.requested_base_lr, "update": "after optimizer.step"},
        "epochs": max_epoch, "actual_max_iterations": max_iterations,
        "train_samples": len(db_train), "iterations_per_epoch": len(trainloader),
        "loader": {"batch_size": trainloader.batch_size, "num_workers": trainloader.num_workers,
                   "pin_memory": trainloader.pin_memory, "drop_last": trainloader.drop_last,
                   "shuffle": True},
        "transforms": {"image": str(x_transforms), "label": str(y_transforms),
                       "augmentation": str(db_train.img_aug)},
        "online_evaluation": {"split": "test_vol", "cases": 12, "updates_parameters": False},
    }
    write_json(snapshot_path, "training_details.json", details)
    logging.info("TRAINING_DETAILS %s", details)
    best_performance = 0.0
    online = OnlineTopN(args, snapshot_path)
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        model.train()
        epoch_start = time.perf_counter()
        epoch_loss = epoch_ce = epoch_dice = 0.0
        batches = 0
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            # print("data shape---------", image_batch.shape, label_batch.shape)
            image_batch, label_batch = image_batch.cuda(), label_batch.squeeze(1).cuda()
            outputs = model(image_batch)
            # outputs = F.interpolate(outputs, size=label_batch.shape[1:], mode='bilinear', align_corners=False)
            loss_ce = ce_loss(outputs, label_batch[:].long())
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            # 总损失为交叉熵与Dice损失加权和，前者对每个位置的类别预测进行监督，后者改善区域重叠的优化目标。两项权重保持作者原始代码0.4与0.6。不能提前argmax，因为离散操作不能为正常反向传播提供连续梯度。
            loss = 0.4 * loss_ce + 0.6 * loss_dice
            # print("loss-----------", loss)
            lr_used = optimizer.param_groups[0]['lr']
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # 多项式衰减以实际最大迭代数为分母、0.9为指数。此处在optimizer.step之后更新参数组的学习率，新的学习率影响下一次优化步骤；与在step之前更新并不严格等价。保持原实现，不将命令行未使用的max_iterations强行替换实际总步数。
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)

            loss_value, ce_value, dice_value = loss.item(), loss_ce.item(), loss_dice.item()
            epoch_loss += loss_value
            epoch_ce += ce_value
            epoch_dice += dice_value
            batches += 1
            logging.info('iteration %d : loss : %f, loss_ce: %f, loss_dice: %f, epoch: %d, batch: %d, lr_used: %.10g, lr_next: %.10g',
                         iter_num, loss_value, ce_value, dice_value, epoch_num + 1, i_batch + 1, lr_used, lr_)

            if iter_num % 20 == 0:
                # 最后一批只有一个样本时使用索引0，避免可视化日志导致训练中断。
                sample_index = min(1, image_batch.size(0) - 1)
                image = image_batch[sample_index, 0:1, :, :]
                image = (image - image.min()) / (image.max() - image.min()).clamp_min(1e-8)
                writer.add_image('train/Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(outputs, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Prediction', outputs[sample_index, ...] * 50, iter_num)
                labs = label_batch[sample_index, ...].unsqueeze(0) * 50
                writer.add_image('train/GroundTruth', labs, iter_num)

        # 每轮训练摘要使用已经计算的batch损失，不增加模型推理；平均值为按batch等权的均值。
        if batches:
            summary = {"epoch": epoch_num + 1, "batches": batches, "global_iteration": iter_num,
                       "mean_batch_loss": epoch_loss / batches, "mean_batch_ce": epoch_ce / batches,
                       "mean_batch_dice_loss": epoch_dice / batches,
                       "lr_next": optimizer.param_groups[0]["lr"],
                       "train_elapsed_seconds": time.perf_counter() - epoch_start}
            append_csv(os.path.join(snapshot_path, "train_epoch_summary.csv"), summary)
            logging.info("TRAIN_EPOCH_SUMMARY %s", summary)

        # 训练 batch 全部完成后，单独执行只读 test_vol 观察；任何指标都不参与优化器或学习率。
        online.after_epoch(model, epoch_num + 1)

        # 固定末轮权重用于原作者复现协议，独立于动态榜单；保留作者原有零基 epoch 文件名。
        if epoch_num == max_epoch - 1 and args.synapse_save_final:
            final_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            atomic_checkpoint(model, final_path)
            logging.info("Saved fixed final checkpoint: %s", final_path)

    online.summarize()
    writer.close()
    return "Training Finished!"
