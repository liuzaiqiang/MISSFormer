import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom
import torch.nn as nn
import SimpleITK as sitk
from torch.nn import functional as F
from torchvision import transforms


# DiceLoss 在这里用于可微训练目标，而非病例级最终评价。它先将整数标签按类别生成 one-hot，再根据 softmax 概率计算分子2倍交集与分母概率平方和、标签平方和。平滑项避免零分母。当前训练损失将背景也纳入按类别平均，且结合0.4交叉熵和0.6 Dice损失；评价则遍历1到8类前景，因此训练 loss 与论文平均Dice不是直接互为补数。保持该实现是为了复现作者设置，若未来改为其他分母、类别权重或排除背景，应作为新的实验方案单独记录。
class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


# 这里是原作者病例指标规则。仅在预测和GT均非空时调用MedPy的Dice及HD95，且没有传入真实voxelspacing；输出距离属于网格单位，不能直接称为真实毫米。原代码在预测非空而GT为空时返回1和0，在其他空集合情况返回0和0，这一规则有明显的科研评价风险：纯假阳性不应被解读为完美分割。为保持历史复现指标口径暂时保留，正式统一比较必须另用预先定义且适用于全部模型的评价器，并记录空集合处理方案，不能在看到结果之后再改变规则。
def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum()>0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    elif pred.sum() > 0 and gt.sum()==0:
        return 1, 0
    else:
        return 0, 0


# 测试使用二维网络处理三维病例：逐切片将图像缩放到请求尺寸，归一化后进行前向及类别argmax，再以最近邻恢复离散掩膜到原切片尺寸，填入同一预测体。随后在完整病例体上逐类别计算Dice和HD95，因此不是简单平均每张二维切片的Dice。输出NIfTI目前采用作者提供的名义 spacing 而非原始医学空间元数据，不能当作真实临床物理坐标。保存的预测必须和参与指标计算的掩膜一致。当前代码没有PNG着色、误差图或EMCAD配色实现，不应宣称已具备这些功能。
def test_single_volume(image, label, net, classes, patch_size=[256, 256], test_save_path=None, case=None, z_spacing=1, metrics_mode='legacy'):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            if x != patch_size[0] or y != patch_size[1]:
                slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)  # previous using 0
            x_transforms = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5])
            ])
            input = x_transforms(slice).unsqueeze(0).float().cuda()

            net.eval()
            with torch.no_grad():
                outputs = net(input)
                # outputs = F.interpolate(outputs, size=slice.shape[:], mode='bilinear', align_corners=False)
                out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                else:
                    pred = out
                prediction[ind] = pred
    else:
        input = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(net(input), dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
    # 两次评估共用完全相同的 MISSFormer 推理与归一化。仅指标计算路径不同。
    if metrics_mode not in ('legacy', 'dice', 'full'):
        raise ValueError('invalid metrics_mode')
    metric_list = []
    for i in range(1, classes):
        pred_i, gt_i = prediction == i, label == i
        if metrics_mode == 'legacy':
            metric_list.append(calculate_metric_percase(pred_i, gt_i))
        elif pred_i.any() and gt_i.any():
            dice = metric.binary.dc(pred_i, gt_i)
            if metrics_mode == 'dice':
                metric_list.append(dice)
            else:
                metric_list.append((dice, metric.binary.hd95(pred_i, gt_i),
                                    metric.binary.jc(pred_i, gt_i), metric.binary.assd(pred_i, gt_i)))
        else:
            # 与 EMCAD 和 MISSFormer 原历史空类规则一致，注意纯假阳性被记为1的局限。
            score = int(pred_i.any() and not gt_i.any())
            metric_list.append(score if metrics_mode == 'dice' else (score, 0, score, 0))

    if test_save_path is not None:
        img_itk = sitk.GetImageFromArray(image.astype(np.float32))
        prd_itk = sitk.GetImageFromArray(prediction.astype(np.float32))
        lab_itk = sitk.GetImageFromArray(label.astype(np.float32))
        img_itk.SetSpacing((1, 1, z_spacing))
        prd_itk.SetSpacing((1, 1, z_spacing))
        lab_itk.SetSpacing((1, 1, z_spacing))
        sitk.WriteImage(prd_itk, test_save_path + '/'+case + "_pred.nii.gz")
        sitk.WriteImage(img_itk, test_save_path + '/'+ case + "_img.nii.gz")
        sitk.WriteImage(lab_itk, test_save_path + '/'+ case + "_gt.nii.gz")
    return metric_list