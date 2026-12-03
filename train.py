import argparse
import logging
import os
from pathlib import Path
from experiment_paths import DATA_ROOT, LIST_DIR, OUTPUT_ROOT, effective_lr, reserve_run_dir, save_config
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
# from networks.segformer import MySegFormer as ViT_seg
from networks.MISSFormer import MISSFormer
from trainer import trainer_synapse
import warnings
warnings.filterwarnings('ignore')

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
    if not Path(args.root_path).is_dir() or not (Path(args.list_dir) / 'train.txt').is_file():
        raise FileNotFoundError('Missing train directory or train.txt: {}, {}'.format(args.root_path, args.list_dir))
    if args.run_dir is None:
        args.output_dir = reserve_run_dir(args.output_dir, args.img_size, args.batch_size, args.max_epochs, args.base_lr, args.seed, args.deterministic)
    else:
        args.output_dir = str(Path(args.run_dir).expanduser().resolve())
        if not Path(args.output_dir).is_dir() or (Path(args.output_dir) / 'config.json').exists():
            raise ValueError('Reserved run directory missing or already used: ' + args.output_dir)
    save_config(args, args.output_dir)

    net = MISSFormer(num_classes=args.num_classes).cuda(0)


    trainer = {'Synapse': trainer_synapse,}
    trainer[dataset_name](args, net, args.output_dir)