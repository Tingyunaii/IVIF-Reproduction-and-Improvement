"""Train original P2Fusion to completion, then train the adapted model from scratch."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch


def run(experiment, device):
    project = Path(__file__).resolve().parents[1]
    for name in ('original', 'adapted'):
        path = Path(experiment).resolve() / (name + '.json')
        config = json.loads(path.read_text(encoding='utf-8'))
        checkpoint = Path(config['run_dir']) / 'last.pt'
        state = torch.load(checkpoint, map_location='cpu', weights_only=False) if checkpoint.exists() else None
        completed = state is not None and int(state['epoch']) >= int(config['train']['epochs']) and int(state['batch_in_epoch']) == 0
        if completed:
            print(name + ' already completed', flush=True)
            continue
        args = [sys.executable, '-u', str(project / 'train_awmm.py'), '--config', str(path), '--device', device]
        args += ['--resume', str(checkpoint)] if state is not None else ['--from-scratch']
        print('Starting ' + name, flush=True)
        subprocess.run(args, cwd=str(project), check=True)
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if int(state['epoch']) < int(config['train']['epochs']) or int(state['batch_in_epoch']) != 0:
            raise RuntimeError(name + ' did not finish all epochs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', default='experiments/awmm_balanced3000_250')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    run(args.experiment, args.device)


if __name__ == '__main__':
    main()
