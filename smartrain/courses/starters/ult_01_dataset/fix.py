from pathlib import Path
import yaml
from smartrain.services.learn.demo_dataset import seed_demo_into_project

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=True, dataset_name="dataset")
data = {
    "path": ds.resolve().as_posix(),
    "train": "train/images",
    "val": "val/images",
    "test": "test/images",
    "nc": 2,
    "names": ["helmet", "vest"],
}
(ds / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
print("DATASET_OK")
