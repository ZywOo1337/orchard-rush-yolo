"""Fine-tune YOLO11n and evaluate the best checkpoint on validation and test data."""

import argparse
import json
import math
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def resolve_data(data_path, output_path):
    """Keep YOLO split paths relative to the source dataset, not the working directory."""
    import yaml

    source = data_path / 'data.yaml' if data_path.is_dir() else data_path
    config = yaml.safe_load(source.read_text(encoding='utf-8'))
    base = (source.parent / config.get('path', '.')).resolve()
    config['path'] = base.as_posix()
    for split in ('train', 'val', 'test'):
        entries = config.get(split)
        if not entries:
            raise ValueError(f'Missing {split} split in {source}')
        if not isinstance(entries, list):
            entries = [entries]
        paths = [(base / entry).resolve() for entry in entries]
        for path in paths:
            if not path.exists():
                raise FileNotFoundError(f'{split} split does not exist: {path}')
        config[split] = [path.as_posix() for path in paths] if len(paths) > 1 else paths[0].as_posix()
    output_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    return base


def annotation_source(folder):
    meta = folder / 'collection.json'
    if meta.exists():
        return json.loads(meta.read_text(encoding='utf-8')).get('annotation_source', 'unspecified')
    return 'unspecified'


def rounded(value):
    number = float(value)
    return round(number, 6) if math.isfinite(number) else None


def summarize(metrics):
    box = metrics.box
    classes = {}
    for metric_index, class_id in enumerate(box.ap_class_index):
        precision, recall, map50, map5095 = box.class_result(metric_index)
        classes[metrics.names[int(class_id)]] = {
            'precision': rounded(precision), 'recall': rounded(recall),
            'map50': rounded(map50), 'map50_95': rounded(map5095),
        }
    return {
        'precision': rounded(box.mp), 'recall': rounded(box.mr),
        'map50': rounded(box.map50), 'map50_95': rounded(box.map),
        'per_class': classes,
        'speed_ms_per_image': {stage: rounded(value) for stage, value in metrics.speed.items()},
    }


def train(args):
    import torch
    import ultralytics
    from ultralytics import YOLO

    output = args.output.resolve()
    run = output / 'train'
    if run.exists():
        raise FileExistsError(f'Training files already exist at {run}. Choose another --output path.')
    output.mkdir(parents=True, exist_ok=True)
    device = ('0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    model_source = Path(args.model)
    model_spec = str(model_source.resolve()) if model_source.is_file() else args.model

    yaml_path = output / 'dataset.resolved.yaml'
    dataset_root = resolve_data(args.data.resolve(), yaml_path)
    params = dict(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=device,
                  workers=0, seed=args.seed, patience=15, amp=args.amp and device != 'cpu',
                  deterministic=True, mosaic=0.55, close_mosaic=min(5, args.epochs // 3),
                  hsv_h=0.012, hsv_s=0.25, hsv_v=0.25, fliplr=0.5, flipud=0.0,
                  plots=True)
    model = YOLO(model_spec)
    model.train(data=str(yaml_path), project=str(output), name='train', **params)
    best = run / 'weights' / 'best.pt'
    checkpoint = args.best_out.resolve()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if best != checkpoint:
        shutil.copy2(best, checkpoint)

    active = YOLO(str(best))
    metrics = {}
    for split in ('val', 'test'):
        result = active.val(data=str(yaml_path), split=split, imgsz=args.imgsz,
                            batch=args.batch, workers=0, device=device, plots=True,
                            project=str(output), name=split, exist_ok=True)
        metrics[split] = summarize(result)

    payload = {
        'model': Path(args.model).name,
        'checkpoint': str(checkpoint),
        'dataset': str(dataset_root),
        'annotation_source': annotation_source(dataset_root),
        'parameters': params,
        'ultralytics': ultralytics.__version__,
        'torch': torch.__version__,
        **metrics,
    }
    metrics_path = output / 'metrics.json'
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Best checkpoint: {checkpoint}\nMetrics: {metrics_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'dataset' / 'data.yaml')
    parser.add_argument('--model', default=str(ROOT / 'weights' / 'yolo11n.pt'))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--imgsz', type=int, default=512)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default='auto', help='auto, cpu, or a CUDA device such as 0')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs' / 'orchard')
    parser.add_argument('--best-out', type=Path, default=ROOT / 'weights' / 'best.pt')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--amp', action='store_true', help='Enable mixed precision on CUDA')
    args = parser.parse_args()
    if min(args.epochs, args.imgsz, args.batch) < 1:
        parser.error('--epochs, --imgsz and --batch must be positive')
    train(args)


if __name__ == '__main__':
    main()
