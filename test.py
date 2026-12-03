import argparse
import logging
import os
from pathlib import Path
from experiment_paths import DATA_ROOT, LIST_DIR, PRETRAINED_ROOT, PROJECT_DIR, reserve_timestamp_dir
import random
import sys
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets.dataset_synapse import Synapse_dataset
from utils import test_single_volume
from networks.MISSFormer import MISSFormer
from trainer import trainer_synapse
from experiment_paths import save_config
from run_metadata import capture_startup, write_json, model_counts
from file_load_audit import configure_file_audit, file_event, load_model_state


parser = argparse.ArgumentParser()
parser.add_argument('--test_volume_dir', type=str, default=None, help='explicit H5 directory; overrides volume_path/test_vol_h5')
parser.add_argument('--volume_path', type=str,
                    default=str(DATA_ROOT), help='root dir for validation volume data')  # for acdc volume_path=root_dir
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
parser.add_argument('--list_dir', type=str,
                    default=str(LIST_DIR), help='list dir')
parser.add_argument('--output_dir', type=str,
                    default=None, help='output dir')   
parser.add_argument('--checkpoint', default=None, help='explicit trained checkpoint; default shared pretrained_pth/MISSFormer/missformer_synapse.pth when output_dir omitted')
parser.add_argument('--run_dir', default=None, help='isolated test result directory')
parser.add_argument('--max_iterations', type=int,default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int, default=400, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24,
                    help='batch_size per gpu')
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
parser.add_argument('--is_savenii', action="store_true", help='whether to save results during inference')
parser.add_argument('--test_save_dir', type=str, default='../predictions', help='saving prediction as nii!')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.05, help='segmentation network learning rate')
parser.add_argument('--seed', type=int, default=1234, help='random seed')
# parser.add_argument('--cfg', type=str, required=True, metavar="FILE", help='path to config file', )
parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )
parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, '
                            'full: cache all data, '
                            'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')

args = parser.parse_args()
if args.dataset == "Synapse":
    args.volume_path = args.test_volume_dir if args.test_volume_dir is not None else os.path.join(args.volume_path, "test_vol_h5")
# config = get_config(args)


def inference(args, model, test_save_path=None):
    db_test = args.Dataset(base_dir=args.volume_path, split="test_vol",img_size=args.img_size, list_dir=args.list_dir)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    model.eval()
    metric_list = 0.0
    per_case = []
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        h, w = sampled_batch["image"].size()[2:]
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        metric_i = test_single_volume(image, label, model, classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                                      test_save_path=test_save_path, case=case_name, z_spacing=args.z_spacing)
        metric_list += np.array(metric_i)
        per_case.append({'case': case_name, 'per_class_dice_hd95': np.asarray(metric_i).tolist()})
        logging.info('idx %d case %s mean_dice %f mean_hd95 %f' % (i_batch, case_name, np.mean(metric_i, axis=0)[0], np.mean(metric_i, axis=0)[1]))
    metric_list = metric_list / len(db_test)
    for i in range(1, args.num_classes):
        logging.info('Mean class %d (%s) mean_dice %f mean_hd95 %f' % (i, ['aorta', 'gallbladder', 'left kidney', 'right kidney', 'liver', 'pancreas', 'spleen', 'stomach'][i-1], metric_list[i-1][0], metric_list[i-1][1]))
    performance = np.mean(metric_list, axis=0)[0]
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    logging.info('Testing performance in best val model: mean_dice : %f mean_hd95 : %f' % (performance, mean_hd95))
    write_json(args.run_dir, "test_metrics.json", {
        "checkpoint": args.checkpoint, "split": "test_vol", "cases": len(db_test),
        "metric_order": ["dice_fraction", "hd95_grid_units"],
        "class_names": ['aorta', 'gallbladder', 'left kidney', 'right kidney', 'liver', 'pancreas', 'spleen', 'stomach'],
        "per_case": per_case, "per_class": metric_list.tolist(),
        "mean_dice": float(performance), "mean_hd95": float(mean_hd95),
    })
    return "Testing Finished!"


if __name__ == "__main__":
    # Respect externally supplied CUDA_VISIBLE_DEVICES.
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_config = {
        'Synapse': {
            'Dataset': Synapse_dataset,
            'volume_path': args.volume_path,
            'list_dir': args.list_dir,
            'num_classes': 9,
            'z_spacing': 1,
        },
    }
    dataset_name = args.dataset
    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.volume_path = dataset_config[dataset_name]['volume_path']
    args.Dataset = dataset_config[dataset_name]['Dataset']
    args.list_dir = dataset_config[dataset_name]['list_dir']
    args.z_spacing = dataset_config[dataset_name]['z_spacing']
    args.is_pretrain = True

    if args.img_size != 224:
        raise ValueError('MISSFormer bridge is fixed at 224x224')
    # 权重选择优先使用显式checkpoint路径，其次保留旧版output_dir选择行为，最后才回退到项目上四级的共享默认权重。共享默认名不是官方发布文件的证据；必须存在真实权重且与模型结构严格匹配，禁止静默跳过不匹配参数。
    if args.checkpoint:
        snapshot = args.checkpoint
    elif args.output_dir:
        snapshot = os.path.join(args.output_dir, 'best_model.pth')
        if not os.path.isfile(snapshot):
            snapshot = os.path.join(args.output_dir, 'best.pth')
        if not os.path.isfile(snapshot):
            snapshot = os.path.join(args.output_dir, 'epoch_'+str(args.max_epochs-1)+'.pth')
    else:
        snapshot = str(PRETRAINED_ROOT / 'missformer_synapse.pth')
    snapshot = str(Path(snapshot).expanduser().resolve())
    snapshot_name = snapshot.split('/')[-1]

    if args.run_dir:
        log_folder = str(Path(args.run_dir).expanduser().resolve())
        os.makedirs(log_folder, exist_ok=True)
    else:
        parent = Path(snapshot).parent / 'test_results'
        if str(Path(snapshot)).startswith(str(PRETRAINED_ROOT.parent) + os.sep):
            parent = PROJECT_DIR / 'test_results' / 'MISSFormer'
        log_folder = reserve_timestamp_dir(parent, prefix='test_Synapse_')
    args.checkpoint = snapshot
    args.run_dir = log_folder
    args.volume_path = str(Path(args.volume_path).expanduser().resolve())
    args.list_dir = str(Path(args.list_dir).expanduser().resolve())
    args.test_save_dir = os.path.join(log_folder, 'predictions') if args.is_savenii else None
    if (Path(log_folder) / 'config.json').exists():
        raise ValueError('Test run directory already used: ' + log_folder)
    configure_file_audit(log_folder)
    if not os.path.isfile(snapshot):
        file_event('FAILED', 'checkpoint', snapshot, error='Checkpoint does not exist')
        raise FileNotFoundError('MISSFormer checkpoint not found: ' + snapshot)
    save_config(args, log_folder)
    capture_startup(args, log_folder, torch, 'test', checkpoint=snapshot)
    logging.basicConfig(filename=log_folder + '/'+snapshot_name+".txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('Checkpoint: %s', snapshot)
    logging.info(snapshot_name)
    net = MISSFormer(num_classes=args.num_classes).cuda(0)
    # 使用CPU映射反序列化完整模型权重，再复制到GPU实例的对应参数和缓冲区。strict=True检查缺失和多余键，并对尺寸不匹配抛出异常，避免使用部分加载的模型产生虚假测试结果。只加载来自可信来源的checkpoint，旧PyTorch的反序列化可能执行不可信内容。
    msg = load_model_state(torch, net, snapshot, strict=True, kind='checkpoint')
    print('MISSFormer checkpoint:', snapshot, msg)
    logging.info("MODEL_PARAMETERS %s", model_counts(net))

    if args.is_savenii:
        args.test_save_dir = os.path.join(log_folder, 'predictions')
        test_save_path = args.test_save_dir 
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    inference(args, net, test_save_path)


