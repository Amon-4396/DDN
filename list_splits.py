# -*- coding: utf-8 -*-
"""Generate an exact train/test split list for a dataset directory.

Run on the machine that hosts the dataset:
    python list_splits.py --dataset_dir /path/to/GOPRO_stack --output split_list.txt
"""
import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', required=True,
                        help='dataset root containing train/ and test/ subdirectories')
    parser.add_argument('--output', default='split_list.txt')
    args = parser.parse_args()

    train_dir = os.path.join(args.dataset_dir, 'train')
    test_dir = os.path.join(args.dataset_dir, 'test')
    train = sorted(os.listdir(train_dir))
    test = sorted(os.listdir(test_dir))

    with open(args.output, 'w') as f:
        f.write('[train]\n')
        f.writelines(n + '\n' for n in train)
        f.write('\n[test]\n')
        f.writelines(n + '\n' for n in test)

    print(f'wrote {len(train)} train entries and {len(test)} test entries to {args.output}')


if __name__ == '__main__':
    main()
