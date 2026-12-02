from pathlib import Path

# 当前文件的位置
CURRENT_FILE = Path(__file__).resolve()

# 项目根目录
PROJECT_ROOT = CURRENT_FILE.parents[2]

# 数据目录
DATA_DIR = PROJECT_ROOT / "data"

# 输入目录
INPUT_DIR = DATA_DIR / "input"

# 输出目录
OUTPUT_DIR = DATA_DIR / "output"