"""Command-line entry point: `industrial-anomaly prepare | train | calibrate | evaluate`."""

import argparse
import json
from pathlib import Path

import yaml

from .data import SPLITS, prepare
from .evaluation import calibrate, evaluate
from .training import train


def build_parser():
    parser = argparse.ArgumentParser(description='MVTec AD controlled anomaly experiments')
    commands = parser.add_subparsers(dest='command', required=True)

    prepare_parser = commands.add_parser('prepare', help='audit a category and write its split manifest')
    prepare_parser.add_argument('--root', required=True, help='MVTec AD root folder')
    prepare_parser.add_argument('--category', choices=['bottle', 'carpet'], required=True)
    prepare_parser.add_argument('--output', required=True, help='manifest JSON to write')
    prepare_parser.add_argument('--split-seed', type=int, default=2026)

    for command in ('train', 'calibrate', 'evaluate'):
        command_parser = commands.add_parser(command)
        command_parser.add_argument('--root', required=True, help='MVTec AD root folder')
        command_parser.add_argument('--manifest', required=True)
        command_parser.add_argument('--output', required=True)
        # Training picks the GPU when available; calibration and evaluation are cheap enough for the CPU.
        command_parser.add_argument('--device', default=None if command == 'train' else 'cpu')
        if command == 'train':
            command_parser.add_argument('--config', required=True, help='YAML file from configs/')
            command_parser.add_argument('--resume', action='store_true')
        else:
            command_parser.add_argument('--checkpoint', required=True)
        if command == 'evaluate':
            command_parser.add_argument('--thresholds', required=True)
    return parser


def main():
    arguments = build_parser().parse_args()
    if arguments.command == 'prepare':
        manifest = prepare(arguments.root, arguments.category, arguments.output, arguments.split_seed)
        print('Audit:', manifest['audit'])
        print({split: sum(record['split'] == split for record in manifest['records']) for split in SPLITS})
        return
    manifest = json.loads(Path(arguments.manifest).read_text())
    if arguments.command == 'train':
        config = yaml.safe_load(Path(arguments.config).read_text())
        train(arguments.root, manifest, config, arguments.output, arguments.resume, arguments.device)
    elif arguments.command == 'calibrate':
        print(calibrate(arguments.root, manifest, arguments.checkpoint, arguments.output, arguments.device))
    else:
        print(
            evaluate(
                arguments.root, manifest, arguments.checkpoint, arguments.thresholds, arguments.output, arguments.device
            )
        )


if __name__ == '__main__':
    main()
