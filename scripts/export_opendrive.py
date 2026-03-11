#!/usr/bin/env python3
"""
从当前 CARLA 场景导出 OpenDRIVE 地图（.xodr），用于 Milestone 3 全局规划。

用法：
  # CARLA 已启动且已加载某个 town 时
  python3 scripts/export_opendrive.py
  python3 scripts/export_opendrive.py --host 127.0.0.1 --port 2000 --output maps/Town01.xodr
"""

import argparse
import os
import sys

try:
    import carla
except ImportError:
    print("需要安装 carla 包: pip install carla", file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Export current CARLA map to OpenDRIVE (.xodr)")
    parser.add_argument("--host", default="127.0.0.1", help="CARLA server host")
    parser.add_argument("--port", type=int, default=2000, help="CARLA server port")
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output .xodr file path (default: maps/<map_name>.xodr in repo root)",
    )
    args = parser.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)

    try:
        world = client.get_world()
        carla_map = world.get_map()
    except Exception as e:
        print(f"连接 CARLA 或获取地图失败: {e}", file=sys.stderr)
        sys.exit(1)

    map_name = carla_map.name
    opendrive_xml = carla_map.to_opendrive()

    if args.output:
        out_path = args.output
    else:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        maps_dir = os.path.join(repo_root, "maps")
        os.makedirs(maps_dir, exist_ok=True)
        out_path = os.path.join(maps_dir, f"{map_name}.xodr")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(opendrive_xml)

    print(f"已导出: {out_path} (map: {map_name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
