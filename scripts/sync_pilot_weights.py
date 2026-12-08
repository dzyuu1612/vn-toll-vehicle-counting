"""Đồng bộ checkpoint VN-6 tốt nhất từ `runs/step5_training/` vào `weights/pilot_vn6/`."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vn_traffic.detectors.weights_registry import (  # noqa: E402
    load_registered_weights,
    sync_pilot_weights,
)


def main() -> int:
    sync_pilot_weights(PROJECT_ROOT)
    verified = load_registered_weights(PROJECT_ROOT)
    print(f"Synced {len(verified)} VN-6 pilot checkpoints into weights/pilot_vn6/:")
    for item in verified:
        map50 = item.get("golden_map50")
        map50_str = f"{map50:.4f}" if isinstance(map50, (int, float)) else "N/A"
        print(
            f"  - {item['model_key']:10s} | recipe={item['recipe_id']} | "
            f"val_f1={item['val_f1']:.4f} | map50={map50_str} | "
            f"conf={item['best_conf']:.2f} | path={item['weights_path']}"
        )
    return 0 if len(verified) == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
