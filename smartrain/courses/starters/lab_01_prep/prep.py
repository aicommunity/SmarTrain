import shutil
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=True, dataset_name="dataset")
out = root / "output" / "prep_demo"
if out.exists():
    shutil.rmtree(out)
shutil.copytree(ds, out)
# trivial "prep": drop test split to simulate filter
shutil.rmtree(out / "test", ignore_errors=True)
print("PREP_OK")
