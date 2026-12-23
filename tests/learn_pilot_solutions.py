"""Examples for automated acceptance only. Never installed as lesson material."""

SOLUTIONS = {
    "ult_02_train": '''def train_model(config, model_factory, train_or_reuse):
    model = model_factory(config["weights"])
    return train_or_reuse(model.train, **config["options"])
''',
    "ult_03_val": '''def evaluate(weights, config, model_factory):
    return model_factory(weights).val(**config)


def class_metrics(box, names):
    return [dict(class_id=int(k), name=names[int(k)], **dict(zip(
        ("precision", "recall", "map50", "map50_95"), map(float, box.class_result(i)))))
        for i,k in enumerate(box.ap_class_index)]
''',
    "ult_04_predict": '''def predict_frames(model, sources, config):
    return model.predict(source=sources, **config)


def summarize(frames):
    from collections import Counter
    counts = Counter(str(i) for ids in frames.values() for i in ids)
    return dict(empty=sum(not ids for ids in frames.values()), total=sum(counts.values()), classes=dict(counts))
''',
    "st_02_scan": '''def read_dataset(index_path, dataset_name):
    import json
    row = json.loads(index_path.read_text(encoding="utf-8")).get(dataset_name)
    if row is not None:
        return dict(name=dataset_name, **{k: row[k] for k in ("classes","data_path","source_ref","elements_count")})
''',
    "st_05_analyze": '''def select_run(rows, metric_name, dataset_hash):
    candidates = {}
    for row in rows:
        if row.get("training_ok") != "True" or row.get("dataset_hash") != dataset_hash:
            continue
        try:
            score = float(row[metric_name])
        except (ValueError, KeyError, TypeError):
            continue
        if 0 <= score <= 1:
            candidates[row["run_name"]] = score
    return max(candidates, key=candidates.get) if candidates else None
''',
    "lab_01_prep": '''def frame_share(labels_by_frame, class_id):
    count = sum(class_id in ids for ids in labels_by_frame.values())
    n = len(labels_by_frame)
    return dict(count=count, total=n, share=count/n if n else None)
''',
    "lab_02_knobs": '''def run_series(sizes,run_one,output_dir):
    import json
    rows = [run_one(size) for size in sizes]
    (output_dir/"series.json").write_text(json.dumps(rows),encoding="utf-8")
''',
}
