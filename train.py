import argparse
import logging
import os
from pathlib import Path
from experiment_paths import DATA_ROOT, LIST_DIR, OUTPUT_ROOT, effective_lr, reserve_run_dir, save_config
from synapse_candidate_selection import validate_topk_config
from run_metadata import capture_startup
from file_load_audit import configure_file_audit, audited_read, file_event
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
# from networks.segformer import MySegFormer as ViT_seg
from networks.MISSFormer import MISSFormer
from trainer import trainer_synapse
import warnings
warnings.filterwarnings('ignore')

# 以下 argparse 定义负责接收命令行超参数与路径。需要区别声明的选项和实际生效的功能：max_iterations、AMP、resume 等原代码存在声明，但 trainer 未实现对应控制，不能据此宣称支持。默认路径由 experiment_paths 统一定义，避免 Shell 和 Python 各维护一套硬编码路径。
parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default=str(DATA_ROOT), help='root dir for data')
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--list_dir', type=str,
                    default=str(LIST_DIR), help='list dir')
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
parser.add_argument('--output_dir', type=str, 
                    default=str(OUTPUT_ROOT),help='output dir')                   
parser.add_argument('--volume_path', default=str(DATA_ROOT / 'test_vol_h5'), help='12-case H5 observation directory')
parser.add_argument('--synapse_topk_enabled', type=int, choices=[0,1], default=1)
parser.add_argument('--synapse_topk_size', type=int, default=6)
parser.add_argument('--synapse_topk_dice_threshold', type=float, default=0.0, help='inclusive Dice percentage; 0 avoids assuming EMCAD threshold transfers')
parser.add_argument('--synapse_save_final', type=int, choices=[0,1], default=1, help='save fixed final epoch for original protocol in addition to ranking')
parser.add_argument('--run_dir', default=None, help='existing reserved experiment directory from launcher')
parser.add_argument('--max_iterations', type=int,
                    default=90000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int,
                    default=400, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int,
                    default=24, help='batch_size per gpu')
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.05,
                    help='segmentation network learning rate')
parser.add_argument('--img_size', type=int,
                    default=224, help='input patch size of network input')
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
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
    args.root_path = os.path.join(args.root_path, "train_npz")
# config = get_config(args)


if __name__ == "__main__":
    # Respect CUDA_VISIBLE_DEVICES supplied by the shell; logical cuda:0 is the first visible card.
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

    dataset_name = args.dataset
    dataset_config = {
        'Synapse': {
            'root_path': args.root_path,
            'list_dir': args.list_dir,
            'num_classes': 9,
        },
    }

    # 保存用户请求的学习率，再应用原作者的条件缩放规则。这样 config.json 能区分传入值和真实训练值，实验目录按实际生效学习率构造。缩放不是普遍适用的线性规则，仅在原代码所规定的非24且可被5整除的批量下触发。
    args.requested_base_lr = args.base_lr
    args.base_lr = effective_lr(args.batch_size, args.base_lr)
    if args.img_size != 224:
        raise ValueError('MISSFormer bridge is fixed at 224x224')
    if args.n_gpu != 1:
        raise ValueError('This launcher supports one visible GPU only')
    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.root_path = dataset_config[dataset_name]['root_path']
    args.list_dir = dataset_config[dataset_name]['list_dir']

    args.root_path = str(Path(args.root_path).expanduser().resolve())
    args.list_dir = str(Path(args.list_dir).expanduser().resolve())
    if args.run_dir is None:
        args.output_dir = reserve_run_dir(args.output_dir, args.img_size, args.batch_size, args.max_epochs, args.base_lr, args.seed, args.deterministic)
    else:
        args.output_dir = str(Path(args.run_dir).expanduser().resolve())
        if not Path(args.output_dir).is_dir() or (Path(args.output_dir) / 'config.json').exists():
            raise ValueError('Reserved run directory missing or already used: ' + args.output_dir)
    args.run_dir = args.output_dir
    configure_file_audit(args.output_dir)
    if not Path(args.root_path).is_dir() or not (Path(args.list_dir) / 'train.txt').is_file():
        missing = args.root_path if not Path(args.root_path).is_dir() else str(Path(args.list_dir) / 'train.txt')
        file_event('FAILED', 'preflight', missing, error='Missing training directory or list')
        raise FileNotFoundError('Missing train directory or train.txt: {}, {}'.format(args.root_path, args.list_dir))
    validate_topk_config(args.synapse_topk_enabled, args.synapse_topk_size, args.synapse_topk_dice_threshold)
    args.volume_path = str(Path(args.volume_path).expanduser().resolve())
    test_list = Path(args.list_dir) / 'test_vol.txt'
    if not Path(args.volume_path).is_dir() or not test_list.is_file():
        missing = args.volume_path if not Path(args.volume_path).is_dir() else str(test_list)
        file_event('FAILED', 'preflight', missing, error='Missing test volume directory or list')
        raise FileNotFoundError('Missing test_vol_h5 or test_vol.txt')
    with audited_read('split_list', test_list):
        test_cases = [x.strip() for x in test_list.read_text().splitlines() if x.strip()]
    train_list = Path(args.list_dir) / 'train.txt'
    with audited_read('split_list', train_list):
        train_cases = {x.strip().split('_slice')[0] for x in train_list.read_text().splitlines() if x.strip()}
    if len(test_cases) != 12 or len(set(test_cases)) != 12 or set(test_cases) & train_cases:
        raise ValueError('Expected 12 unique test cases, disjoint from training cases')
    for case in test_cases:
        if not (Path(args.volume_path) / (case + '.npy.h5')).is_file():
            file_event('FAILED', 'preflight', Path(args.volume_path) / (case + '.npy.h5'), error='Missing test volume')
            raise FileNotFoundError('Missing test volume: ' + case)
    save_config(args, args.output_dir)
    # 在创建网络前保存配置与环境，启动失败时也能追溯本次实验。
    capture_startup(args, args.output_dir, torch, 'train')

    # 实例化真实主模型，Synapse包含背景和八个前景器官，因此输出九个logits通道。逻辑cuda:0是CUDA_VISIBLE_DEVICES映射后的第一张可见显卡；不再在Python内部覆盖Shell指定的物理卡。主模型构造函数中的encoder_pretrained参数未参与读取，不额外引入预训练。
    file_event('SKIPPED', 'pretrained_weights', reason='Original MISSFormer training does not load external pretrained weights; encoder_pretrained is unused')
    net = MISSFormer(num_classes=args.num_classes).cuda(0)


    trainer = {'Synapse': trainer_synapse,}
    trainer[dataset_name](args, net, args.output_dir)