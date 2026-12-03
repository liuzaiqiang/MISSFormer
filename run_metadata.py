"""实验溯源日志：只读取配置、版本和清单，不改变随机状态、网络或优化器。兼容 Python 3.6。"""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from experiment_paths import PROJECT_DIR
from file_load_audit import audited_read, file_event


def write_json(directory, name, payload):
    """原子写入结构化记录，避免正常进程中断时留下半个 JSON 文件。"""
    path = Path(directory) / name
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, sort_keys=True, default=str)
        stream.write("\n")
    os.replace(str(temporary), str(path))
    return str(path)


def sha256_file(path):
    """分块计算文件哈希，不加载完整权重到内存。"""
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_probe(*arguments):
    # git 可能未安装，或者代码由压缩包部署；此时明确记录不可用，不阻止训练。
    try:
        result = subprocess.run(["git", "-C", str(PROJECT_DIR)] + list(arguments),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def runtime_info(torch):
    info = {
        "local_time": datetime.now().astimezone().isoformat(),
        "hostname": platform.node(), "platform": platform.platform(),
        "pid": os.getpid(), "cwd": os.getcwd(), "python": sys.version,
        "python_executable": sys.executable, "argv": list(sys.argv),
        "environment": {key: os.environ.get(key) for key in (
            "CONDA_BASE", "CONDA_ENV_PREFIX", "CONDA_PREFIX", "CUDA_VISIBLE_DEVICES",
            "RUN_ID", "RUN_PURPOSE", "QUEUE_DIR", "LAUNCH_LOG_FILE")},
        "git": {"commit": git_probe("rev-parse", "HEAD"),
                "branch": git_probe("rev-parse", "--abbrev-ref", "HEAD"),
                "tracked_status": git_probe("status", "--porcelain", "--untracked-files=no"),
                "status_scope": "tracked files only; no source patch archived"},
        "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }
    try:
        info["cudnn_version"] = torch.backends.cudnn.version()
        info["cuda_devices"] = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            info["cuda_devices"].append({"logical_index": index, "name": properties.name,
                                         "total_memory_bytes": properties.total_memory,
                                         "compute_capability": [properties.major, properties.minor]})
    except Exception as exc:
        info["cuda_probe_error"] = str(exc)
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version",
                                 "--format=csv,noheader"], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True, timeout=5)
        info["nvidia_smi_physical_devices"] = result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        info["nvidia_smi_physical_devices"] = None
    # 只读已安装包元数据，避免导入额外深度学习库或改变随机状态。
    try:
        import pkg_resources
        packages = ("torch", "torchvision", "numpy", "scipy", "h5py", "MedPy",
                    "SimpleITK", "imgaug", "einops", "tensorboardX", "tqdm", "Pillow")
        versions = {}
        for package in packages:
            try:
                versions[package] = pkg_resources.get_distribution(package).version
            except pkg_resources.DistributionNotFound:
                versions[package] = None
        info["package_versions"] = versions
    except Exception as exc:
        info["package_probe_error"] = str(exc)
    return info


def capture_startup(args, directory, torch, phase, checkpoint=None):
    """记录实际解析后的参数、运行环境及真正使用的列表文件快照。"""
    directory = Path(directory)
    metadata = runtime_info(torch)
    metadata.update(phase=phase, model="MISSFormer", dataset=args.dataset,
                    run_dir=str(directory.resolve()))
    split_root = directory / "data_split"
    split_root.mkdir(exist_ok=True)
    names = ("train.txt", "test_vol.txt") if phase == "train" else ("test_vol.txt",)
    splits = {}
    for name in names:
        source = Path(args.list_dir) / name
        with audited_read('split_list_snapshot', source):
            raw = source.read_bytes()
            decoded = raw.decode('utf-8')
        target = split_root / name
        target.write_bytes(raw)
        rows = [line.strip() for line in decoded.splitlines() if line.strip()]
        cases = {line.split("_slice")[0] for line in rows} if name == "train.txt" else set(rows)
        splits[name] = {"source": str(source.resolve()), "snapshot": str(target.relative_to(directory)),
                        "sha256": hashlib.sha256(raw).hexdigest(), "entries": len(rows),
                        "unique_cases": len(cases), "case_ids": sorted(cases)}
    metadata["data_splits"] = splits
    metadata["data_hash_scope"] = "list files only; no full NPZ/H5 content hash"
    # 以下为原作者历史声明但实际训练/测试流程不使用的参数；避免将声明误作有效配置。
    metadata["legacy_inactive_cli"] = ["max_iterations", "opts", "zip", "cache_mode", "resume",
                                       "accumulation_steps", "use_checkpoint", "amp_opt_level",
                                       "tag", "eval", "throughput"]
    if phase == "train":
        metadata["initialization"] = "original MISSFormer initialization; no external checkpoint loaded"
    if checkpoint is not None:
        checkpoint = Path(checkpoint).resolve()
        with audited_read('checkpoint_fingerprint', checkpoint):
            metadata["checkpoint"] = {"path": str(checkpoint), "size_bytes": checkpoint.stat().st_size,
                                      "sha256": sha256_file(checkpoint)}
        original_config = checkpoint.parent / "config.json"
        if original_config.is_file():
            try:
                with audited_read('source_train_config', original_config):
                    source_config = json.loads(original_config.read_text(encoding="utf-8"))
                write_json(directory, "source_train_config.json", source_config)
                metadata["source_train_config"] = {"path": str(original_config),
                                                  "sha256": sha256_file(original_config),
                                                  "snapshot": "source_train_config.json"}
            except (ValueError, OSError) as exc:
                metadata["source_train_config"] = {"path": str(original_config), "error": str(exc)}
        else:
            metadata["source_train_config"] = None
            file_event('SKIPPED', 'source_train_config', original_config, reason='Optional original training config not found')
        metadata["test_cli_note"] = "test CLI batch_size/base_lr/max_epochs are not proof of training hyperparameters; consult source_train_config"
    write_json(directory, "run_metadata.json", metadata)
    print("[RUN_CONFIG] " + json.dumps(vars(args), ensure_ascii=False, sort_keys=True, default=str), flush=True)
    print("[RUN_METADATA] " + json.dumps(metadata, ensure_ascii=False, sort_keys=True, default=str), flush=True)
    return metadata


def model_counts(model):
    return {"parameters_total": sum(p.numel() for p in model.parameters()),
            "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
