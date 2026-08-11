import json
import math
import sys
import numpy
import argparse

from recognizers.analysis.print_table_util import (
    run_main,
    Column,
    format_text,
    format_float,
    format_mean_and_variance
)

def get_best_trial(cache):
    trials = cache['trials']
    if trials:
        return trials[cache['best_index']]

def get_best_index(cache):
    trials = cache['trials']
    if trials:
        return numpy.argmin([
            trial.info['train']['best_validation_scores']['recognition_cross_entropy']
            for trial in trials
        ])

def make_accuracy_readers(dataset_name):
    def get_all_accuracy(cache):
        trials = cache['trials']
        result = []
        for trial in trials:
            scores_path = trial.path / 'eval' / f'{dataset_name}.json'
            try:
                with scores_path.open() as fin:
                    data = json.load(fin)
                    result.append(data['scores']['recognition_accuracy'])
            except (FileNotFoundError, json.decoder.JSONDecodeError, KeyError):
                continue
        return result

    def get_mean_accuracy(cache):
        scores = cache[f'all_{dataset_name}_accuracy']
        if scores:
            return numpy.mean(scores), numpy.std(scores)
        return None

    def get_max_accuracy(cache):
        scores = cache[f'all_{dataset_name}_accuracy']
        if scores:
            return max(scores)
        return None

    return get_all_accuracy, get_mean_accuracy, get_max_accuracy


def main():
    parser = argparse.ArgumentParser(add_help=False) 
    parser.add_argument('--lengths', type=int, nargs='+', required=True)
    
    args, remaining_argv = parser.parse_known_args()
    
    target_splits = ['test'] + [f'test-{n}' for n in args.lengths]
    
    split_callbacks = {}
    columns_config = [Column('Model', 'l', 'label', format_text())]

    for split in target_splits:
        all_fn, mean_fn, max_fn = make_accuracy_readers(split)
        
        split_callbacks[f'all_{split}_accuracy'] = all_fn
        split_callbacks[f'mean_{split}_accuracy'] = mean_fn
        split_callbacks[f'max_{split}_accuracy'] = max_fn
        
        display_name = "ID Baseline" if split == 'test' else f"n={split.split('-')[-1]}"
        
        columns_config.append(
            Column(f'{display_name} (Mean)', 'c', f'mean_{split}_accuracy', 
                   format_mean_and_variance(places=(3, 2)), bold_max=True, get_comparable_value=lambda x: x[0])
        )
        columns_config.append(
            Column(f'{display_name} (Max)', 'c', f'max_{split}_accuracy', 
                   format_float(places=3), bold_max=True)
        )

    callbacks = {
        'best_trial': get_best_trial,
        'best_index': get_best_index,
    }
    callbacks.update(split_callbacks)

    sys.argv = [sys.argv[0]] + remaining_argv

    run_main(
        columns=columns_config,
        callbacks=callbacks
    )

if __name__ == '__main__':
    main()