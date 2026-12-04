"""Prepare a fixed 1000-per-weather AWMM experiment and matched scratch configs."""
import argparse
import copy
import hashlib
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path

FIVE = ('intensity', 'ssim', 'gradient', 'distill_ir', 'distill_vis')
DECAY_EPOCHS = [40, 80, 120, 160, 200]


def prepare(source_dir, reference_config, output_dir, seed=3407, milestones=None):
    source_dir, output_dir = Path(source_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError('Experiment already exists: ' + str(output_dir))
    config = json.loads(Path(reference_config).read_text(encoding='utf-8'))
    if config.get('model_variant', 'awmm') != 'awmm' or config['dataset']['input_mode'] != 'original_y':
        raise ValueError('Reference config must describe the full AWMM original_y model')
    if config['dataset'].get('task', 'awmm') != 'awmm':
        raise ValueError('Use the AWMM experiment config')
    documents = {}
    for split in ('train', 'val', 'test'):
        doc = json.loads((source_dir / (split + '.json')).read_text(encoding='utf-8'))
        if doc.get('schema_version') != 1 or doc.get('split') != split or not doc.get('records'):
            raise ValueError('Invalid manifest: ' + split)
        documents[split] = doc
    for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        for key in ('id', 'group', 'clean_ir_sha256', 'clean_vis_sha256'):
            if {r[key] for r in documents[left]['records']} & {r[key] for r in documents[right]['records']}:
                raise ValueError('Source split overlap: {} / {} / {}'.format(left, right, key))
    rows = documents['train']['records']
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Source train list must contain unique candidate IDs')
    if any(r['weather'] not in ('Haze', 'Rain', 'Snow') for r in rows):
        raise ValueError('Expected Haze, Rain, Snow scene samples')
    rng = random.Random(seed)
    selected, counts = [], {}
    for weather in ('Haze', 'Rain', 'Snow'):
        pool = sorted((r for r in rows if r['weather'] == weather), key=lambda r: r['id'])
        if weather == 'Haze':
            if len(pool) != 669:
                raise ValueError('Expected the existing 669 Haze training candidates; got ' + str(len(pool)))
            draws = pool + [rng.choice(pool) for _ in range(331)]
        else:
            if len(pool) < 1000:
                raise ValueError('Insufficient ' + weather + ' candidates')
            draws = rng.sample(pool, 1000)
        selected.extend(copy.deepcopy(draws))
        counts[weather] = dict(source=len(pool), draws=len(draws), unique=len({r['id'] for r in draws}),
                               levels=dict(Counter(r['level'] for r in draws)))
    rng.shuffle(selected)
    steps = math.ceil(3000 / int(config['train']['batch_size']))
    schedule = [steps * epoch for epoch in DECAY_EPOCHS] if milestones is None else list(milestones)
    if not schedule or any(not isinstance(v, int) or v <= 0 for v in schedule) or schedule != sorted(set(schedule)):
        raise ValueError('Milestones must be positive strictly increasing integer update steps')
    report = dict(seed=seed, sampling='Fixed once, same list for both models and every epoch; loader shuffles each epoch',
                  counts=counts, train_draws=3000, unique_samples=len({r['id'] for r in selected}),
                  batch_size=config['train']['batch_size'], epochs=250, batches_per_epoch=steps,
                  maximum_update_steps=steps * 250, milestones=schedule,
                  nominal_decay_epochs=[v / steps for v in schedule],
                  unreachable_milestones=[v for v in schedule if v > steps * 250],
                  source_manifest_sha256={s: hashlib.sha256((source_dir / (s+'.json')).read_bytes()).hexdigest() for s in documents})
    full = copy.deepcopy(config)
    for key in ('initialization', 'baseline_reference'):
        full.pop(key, None)
    full['dataset']['manifest_dir'] = str(output_dir / 'splits')
    full['train'].update(seed=seed, epochs=250, milestones=schedule, validation_batch_limit=0)
    full['init_checkpoint'] = None
    full['model_variant'] = 'awmm'
    full['run_dir'] = str(output_dir / 'runs/adapted')
    full['experiment_note'] = 'Balanced AWMM 3000 draws, scratch training, 250 epochs; same fixed samples and schedule as original baseline.'
    baseline = copy.deepcopy(full)
    baseline['model_variant'] = 'original_p2fusion'
    baseline['loss']['weights'] = {key: full['loss']['weights'][key] for key in FIVE}
    baseline['loss'].pop('residual_weight', None)
    baseline['run_dir'] = str(output_dir / 'runs/original')
    baseline['experiment_note'] = 'Original P2Fusion, five clean-reference losses, balanced AWMM scratch training.'
    output_dir.mkdir(parents=True)
    (output_dir / 'splits').mkdir()
    train_doc = dict(documents['train'], records=selected, balanced_sampling=report)
    (output_dir / 'splits/train.json').write_text(json.dumps(train_doc, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    for split in ('val', 'test'):
        shutil.copyfile(source_dir / (split+'.json'), output_dir / 'splits' / (split+'.json'))
    for name, doc in [('original', baseline), ('adapted', full), ('sampling_report', report)]:
        (output_dir / (name+'.json')).write_text(json.dumps(doc, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-splits', required=True)
    parser.add_argument('--reference-config', required=True)
    parser.add_argument('--out', default='experiments/awmm_balanced3000_250')
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--milestones', type=int, nargs='+', default=None)
    args = parser.parse_args()
    report = prepare(args.source_splits, args.reference_config, args.out, args.seed, args.milestones)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report['unreachable_milestones']:
        print('WARNING: milestones beyond the maximum training steps will not be reached.')


if __name__ == '__main__':
    main()
