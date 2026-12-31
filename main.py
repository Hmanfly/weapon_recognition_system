"""Launch the course project on a desktop or presentation computer."""

import argparse
from pathlib import Path
import sys


def resource_root(project: Path, requested: Path | None, *, custom_data=False) -> Path:
    """Resolve the desktop bundle before Window can create a new SQLite database."""
    config = project / ".desktop-root"
    if requested is None and config.is_file():
        location = config.read_text(encoding="utf-8").strip()
        if not location:
            raise ValueError(f"请在 {config} 中填写资源目录")
        requested = project / Path(location).expanduser()
    root = (requested or project).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"资源目录不存在，请检查 --root 参数：{root}")
    if requested is not None and not custom_data:
        workbooks = ("Arms.xlsx", "data/Arms.xlsx", "data/raw/Arms.xlsx")
        if not (root / "models").is_dir() and not any((root / p).is_file() for p in workbooks):
            hint = "如需仅使用已有数据库，请指定 --db。"
            if config.is_file():
                hint += " 省略 --root 可使用本机配置的资源目录。"
            raise ValueError(f"{root} 中没有找到 models 目录或 Arms.xlsx。{hint}")
    return root


def main():
    parser = argparse.ArgumentParser(description="PUBG 游戏音频识别课程工作台")
    parser.add_argument("--root", type=Path, help="资源目录，默认读取项目旁的 .desktop-root 配置或使用项目目录")
    parser.add_argument("--db", type=Path, help="自定义 SQLite 文件路径")
    parser.add_argument("--arms", type=Path, help="自定义课程 Arms.xlsx 路径")
    args = parser.parse_args()
    try:
        root = resource_root(Path(__file__).resolve().parent, args.root,
                             custom_data=args.db is not None or args.arms is not None)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    from PySide6.QtWidgets import QApplication
    from src.gui.window import Window

    app = QApplication(sys.argv[:1])
    app.setApplicationName("PUBG 课程音频识别")
    app.setStyle("Fusion")
    window = Window(root, args.db, args.arms)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
