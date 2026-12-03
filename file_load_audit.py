"""只读文件加载审计。成功每个角色/路径/进程首次记录；训练样本由共享标志跨worker去重。
不改变任何文件内容、模型参数或随机状态。Linux后台任务的stdout与独立审计日志均可追踪。
"""
from contextlib import contextmanager
from datetime import datetime
import json
import logging
import os
from pathlib import Path

_audit_path = None
_seen = set()


def configure_file_audit(directory):
    global _audit_path
    path = str(Path(directory).resolve() / "file_loads.log")
    if _audit_path != path:
        _seen.clear()
        _audit_path = path


def file_event(status, kind, path=None, **details):
    # 不访问整个环境，不输出张量内容。失败不去重，成功仅首次记录。
    resolved = os.path.abspath(os.path.expanduser(str(path))) if path is not None else None
    key = (status, kind, resolved)
    if status in ("SUCCESS", "SKIPPED") and key in _seen:
        return
    record = dict(time=datetime.now().astimezone().isoformat(), status=status,
                  kind=kind, path=resolved, pid=os.getpid(), **details)
    line = "[FILE_LOAD] " + json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
    # O_APPEND保证并发worker的每条短记录追加写入；不持有跨epoch文件句柄。
    if _audit_path is not None:
        fd = os.open(_audit_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            data = (line + "\n").encode("utf-8")
            # Linux本地文件系统上追加写；flock避免多worker发生短写时交错。
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
            while data:
                written = os.write(fd, data)
                if written <= 0:
                    raise OSError("file audit write failed")
                data = data[written:]
        finally:
            os.close(fd)
    logger = logging.getLogger()
    if logger.handlers:
        logger.log(logging.ERROR if status == "FAILED" else logging.INFO, line)
    else:
        print(line, flush=True)
    if status in ("SUCCESS", "SKIPPED"):
        _seen.add(key)


@contextmanager
def audited_read(kind, path, **details):
    """仅在调用方完成实际读/解析后报告成功；异常原样抛出。"""
    try:
        yield
    except Exception as exc:
        file_event("FAILED", kind, path, error_type=type(exc).__name__, error=str(exc), **details)
        raise
    else:
        file_event("SUCCESS", kind, path, **details)


def load_model_state(torch, model, path, strict=True, kind="checkpoint"):
    """区分文件反序列化与应用到模型；strict=False不伪称完整匹配。"""
    file_event("START", kind, path, strict=strict)
    try:
        state = torch.load(path, map_location="cpu")
        result = model.load_state_dict(state, strict=strict)
    except Exception as exc:
        file_event("FAILED", kind, path, strict=strict,
                   error_type=type(exc).__name__, error=str(exc))
        raise
    missing = list(result.missing_keys) if hasattr(result, "missing_keys") else []
    unexpected = list(result.unexpected_keys) if hasattr(result, "unexpected_keys") else []
    file_event("SUCCESS", kind, path, strict=strict, missing_keys=missing,
               unexpected_keys=unexpected, complete_match=not missing and not unexpected)
    return result
