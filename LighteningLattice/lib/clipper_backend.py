"""Load the offline, ABI-matched Windows Clipper wheel bundled with the add-in."""
from pathlib import Path
import importlib
import sys


def load_clipper():
    version = f"cp{sys.version_info.major}{sys.version_info.minor}"
    folder = Path(__file__).resolve().parents[1] / "_vendor" / version
    if not folder.is_dir():
        raise RuntimeError(
            f"缺少 {version} 的几何库。此安装包支持 Windows x64 / Python 3.11–3.14。"
            "请运行项目 tools/vendor_deps.py 重新打包与当前 Fusion 匹配的 wheel。"
        )
    sys.path.insert(0, str(folder))
    try:
        return importlib.import_module("pyclipper")
    except ImportError as exc:
        raise RuntimeError(f"无法加载 {version} 的 Clipper 几何库：{exc}") from exc
    finally:
        sys.path.remove(str(folder))


pc = load_clipper()
