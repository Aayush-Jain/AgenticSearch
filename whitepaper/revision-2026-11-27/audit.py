#!/usr/bin/env python3
"""Offline evidence audit; never starts a model or changes historical artifacts.

Run from repository root:
  uv run --no-project --with numpy==2.5.5 --with matplotlib==3.11.2 python whitepaper/revision-2026-11-27/audit.py
"""
from pathlib import Path
import collections
import csv
import hashlib
import json
import sys
import struct
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'evaluation/src'))
from sid_eval.metrics import paired_bootstrap

SEED = 20261127
N = 10000

def read(path):
    return json.loads(path.read_text())

def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')

def csv_save(name, values):
    with (OUT / name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)

def main():
    base = ROOT / 'runs/track-b'
    slices = read(ROOT / 'configs/slices/opendev.json')['slices']
    expected = set(slices['ckpt100'])
    meta = {r['query_id']: r for r in rows(ROOT / 'data/eval/opendev/meta.jsonl')}
    checks, data_checks, all_scores, summaries, exported = [], [], {}, [], []
    inventory = []
    # Inventory every artifact in the research/data/run/log/whitepaper trees.
    # Hash source research resources and logs, not credentials/SSH files or huge binary indexes.
    for directory in ['research', 'configs', 'data', 'runs', 'logs', 'models', 'whitepaper', 'evaluation/src', 'training/src', 'orchestrator/src', 'services/gateway/src', 'services/search/src', 'serving', 'docs']:
        for p in sorted((ROOT / directory).rglob('*')):
            if not p.is_file() or p.is_relative_to(OUT) or '__pycache__' in p.parts or '.DS_Store' in p.name or p.name in {'ssh_config', 'rclone.conf', 'remote.env'}:
                continue
            item = {'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size}
            if p.suffix in {'.md', '.py', '.yaml', '.tex', '.csv'} and not any(x in p.parts for x in ['checkpoints', '.cache']):
                item['sha256'] = digest(p)
            inventory.append(item)
    save('inventory.json', inventory)
    log_checks = []
    for p in sorted((ROOT / 'logs').rglob('*.log')):
        content = p.read_text(errors='replace')
        log_checks.append({'path': str(p.relative_to(ROOT)), 'sha256': digest(p), 'lines': len(content.splitlines()),
            'error_marker_lines': sum(any(s in line for s in ['ERROR', 'Traceback', 'Exception']) for line in content.splitlines()),
            'resume_marker_lines': sum('resum' in line.casefold() for line in content.splitlines()),
            'note': 'Text pattern counts, not counts of failed episodes or distinct incidents.'})
    save('log_checks.json', log_checks)
    for dataset in ['opentrain', 'opendev']:
        d = ROOT / 'data/eval' / dataset
        manifest = read(d / 'dataset.json')
        for name, sha in manifest['files'].items():
            actual = digest(d / name)
            data_checks.append({'path': str((d / name).relative_to(ROOT)), 'expected': sha, 'actual': actual, 'match': sha == actual})
    identity = read(ROOT / 'data/wiki18/identity.json')
    for name, key in [('registry.tsv', 'registry_sha256'), ('titles.tsv', 'titles_sha256')]:
        actual = digest(ROOT / 'data/wiki18' / name)
        data_checks.append({'path': 'data/wiki18/' + name, 'expected': identity[key], 'actual': actual, 'match': actual == identity[key]})
    train_queries = rows(ROOT / 'data/eval/opentrain/queries.jsonl')
    dev_queries = rows(ROOT / 'data/eval/opendev/queries.jsonl')
    normal = lambda s: ' '.join(s.casefold().split())
    split_check = {
        'train_n': len(train_queries), 'dev_n': len(dev_queries),
        'qid_overlap': len({r['query_id'] for r in train_queries} & {r['query_id'] for r in dev_queries}),
        'normalized_exact_query_overlap': len({normal(r['query']) for r in train_queries} & {normal(r['query']) for r in dev_queries}),
        'ckpt100_source_counts': dict(collections.Counter(meta[q]['source'] for q in expected)),
        'ckpt100_hop_counts': dict(collections.Counter(meta[q]['hops'] for q in expected)),
        'dev_remainder_n': len({r['query_id'] for r in dev_queries} - expected),
        'pool_filter': {k: v for k, v in read(base / 'r0/filtered_pool.json').items() if k != 'qids'},
    }
    for arm in ['r0', 'r2a', 'r2b', 'r2c', 'r2s']:
        for summary in rows(base / arm / 'evals.jsonl'):
            tag = summary['tag']
            p = base / arm / 'evals' / (tag + '.jsonl')
            rr = rows(p)
            good = [r for r in rr if 'recall' in r and 'infra_error' not in r]
            qids = [r['qid'] for r in rr]
            check = {'arm': arm, 'tag': tag, 'n_rows': len(rr), 'unique_qids': len(set(qids)),
                     'duplicates': len(qids) - len(set(qids)), 'missing_ckpt100': len(expected - set(qids)),
                     'extra_qids': len(set(qids) - expected), 'infra_failed': len(rr) - len(good),
                     'path': str(p.relative_to(ROOT)), 'sha256': digest(p), 'mismatches': []}
            assert len(set(qids)) == len(qids), check
            for field, raw in [('recall', 'recall'), ('ndcg', 'ndcg'), ('tokens_mean', 'tokens'), ('agents_mean', 'agents'), ('forks_mean', 'forks'), ('messages_mean', 'messages')]:
                actual = float(np.mean([r[raw] for r in good]))
                precision = 0 if field == 'tokens_mean' else (3 if field.endswith('_mean') else 4)
                if round(actual, precision) != summary[field]:
                    check['mismatches'].append({'field': field, 'recorded': summary[field], 'recomputed': actual})
            if summary['n'] != len(rr) or summary['infra_failed'] != len(rr) - len(good):
                check['mismatches'].append({'field': 'counts'})
            checks.append(check)
            key = arm + '/' + tag
            all_scores[key] = {r['qid']: r for r in good}
            summaries.append({'key': key, **{k: summary.get(k) for k in ['step', 'variant', 'gpu_hours']},
                **{m: float(np.mean([r[m] for r in good])) for m in ['recall', 'ndcg', 'tokens', 'agents']}})
            for r in good:
                exported.append({'key': key, **{k: r[k] for k in ['qid', 'recall', 'ndcg', 'tokens', 'agents']}, 'source': meta[r['qid']]['source'], 'hops': meta[r['qid']]['hops']})
    save('evaluation_checks.json', checks)
    save('data_checks.json', {'file_hashes': data_checks, 'split': split_check})
    csv_save('all_evaluations.csv', summaries)
    csv_save('per_query_scores.csv', exported)
    selected = [
        ('Base single', 'r0/ref-TB-single'),
        ('R2s@0 single', 'r2s/step0000'),
        ('Base width 4', 'r0/ref-TB-width'),
        ('Base coordinator', 'r0/ref-TB-coord'),
        ('R2s@80 single', 'r2s/step0080'),
        ('R2s@100 single', 'r2s/step0100'),
        ('R2s@80 width 3', 'r2s/extra-ckpt100-TB-width3-a3-s0080-t0.7-r0'),
        ('R2s@80 width 4', 'r2s/extra-ckpt100-TB-width-a4-s0080-t0.7-r0'),
        ('R2a@80 messaging', 'r2a/step0080'),
        ('R2c@80 coordinator', 'r2c/step0080'),
        ('R2b@60 fork', 'r2b/step0060'),
        ('R2b@100 fork', 'r2b/step0100'),
        ('R2b@60 single', 'r2b/extra-ckpt100-TB-single-a1-s0060-t0.7-r0'),
        ('R2b@60 width 3', 'r2b/extra-ckpt100-TB-width3-a3-s0060-t0.7-r0'),
        ('R2b@60 width 4', 'r2b/extra-ckpt100-TB-width-s0060-t0.7-r0'),
    ]
    result_rows = []
    by_label = dict(selected)
    for label, key in selected:
        q = sorted(all_scores[key])
        result = {'label': label, 'artifact': key, 'n': len(q)}
        for metric in ['recall', 'ndcg']:
            x = [all_scores[key][i][metric] for i in q]
            b = paired_bootstrap(x, [0] * len(x), n_resamples=N, seed=SEED)
            result.update({metric: b['mean_a'], metric + '_low': b['ci_low'], metric + '_high': b['ci_high']})
        result.update({m: float(np.mean([all_scores[key][i][m] for i in q])) for m in ['tokens', 'agents']})
        result_rows.append(result)
    csv_save('main_results.csv', result_rows)
    pairs = [
        ('R2s@80 single', 'Base single'), ('R2s@80 single', 'R2s@0 single'),
        ('R2b@60 fork', 'R2s@80 single'), ('R2b@60 fork', 'R2s@80 width 3'),
        ('R2b@60 fork', 'R2s@80 width 4'), ('R2b@60 fork', 'R2a@80 messaging'),
        ('R2b@60 fork', 'R2c@80 coordinator'), ('R2s@80 single', 'R2c@80 coordinator'),
        ('R2b@60 fork', 'R2b@60 single'), ('R2b@60 fork', 'R2b@60 width 3'),
        ('R2b@60 fork', 'R2b@60 width 4'), ('R2s@80 width 3', 'R2s@80 single'),
    ]
    comparisons, source_rows = [], []
    for a, b in pairs:
        aa, bb = all_scores[by_label[a]], all_scores[by_label[b]]
        common = sorted(set(aa) & set(bb))
        for metric in ['recall', 'ndcg']:
            stat = paired_bootstrap([aa[q][metric] for q in common], [bb[q][metric] for q in common], n_resamples=N, seed=SEED)
            # p_le_zero is bootstrap mass, not a calibrated hypothesis-test p value.
            stat.pop('p_le_zero')
            comparisons.append({'a': a, 'b': b, 'metric': metric, **stat, 'ties': len(common) - stat['wins'] - stat['losses']})
        for source in ['2wiki', 'hotpot', 'musique']:
            qs = [q for q in common if meta[q]['source'] == source]
            stat = paired_bootstrap([aa[q]['recall'] for q in qs], [bb[q]['recall'] for q in qs], n_resamples=N, seed=SEED)
            stat.pop('p_le_zero')
            source_rows.append({'a': a, 'b': b, 'source': source, **stat})
    csv_save('comparisons.csv', comparisons)
    csv_save('source_comparisons.csv', source_rows)
    training = []
    for arm in ['r2a', 'r2b', 'r2c', 'r2s']:
        steps = rows(base / arm / 'steps.jsonl')
        episodes = rows(base / arm / 'episodes.jsonl')
        q = {r['qid'] for r in episodes}
        training.append({'arm': arm, 'logged_step_rows': len(steps), 'unique_steps': len({r['step'] for r in steps}),
            'step_range': [min(r['step'] for r in steps), max(r['step'] for r in steps)],
            'training_episode_rows': len(episodes), 'training_unique_qids': len(q), 'dev_qid_overlap': len(q & {r['query_id'] for r in dev_queries}),
            'unique_run_ids': len({r['run_id'] for r in episodes}),
            'duplicate_run_id_rows': len(episodes) - len({r['run_id'] for r in episodes}),
            'questions_per_logged_step': dict(collections.Counter(len(r.get('qids', [])) for r in steps)),
            'episodes_per_logged_step': dict(collections.Counter(r['episodes'] for r in steps)),
            'infra_dropped_sum': sum(r.get('infra_dropped', 0) for r in steps),
            'skipped_calls_sum': sum(r.get('skipped_calls', 0) for r in steps),
            'flat_groups_sum': sum(r.get('flat_groups', 0) for r in steps),
            'step_wall_seconds_sum': sum(r['step_s'] for r in steps),
            'last_step_gpu_hours': steps[-1]['gpu_hours'],
            'eval_gpu_hours': {str(r['step']): r['gpu_hours'] for r in rows(base / arm / 'evals.jsonl') if r['tag'].startswith('step')},
        })
    save('training_checks.json', training)
    checkpoints = []
    for arm in ['r2a', 'r2b', 'r2c', 'r2s']:
        manifest = read(base / arm / 'manifest.json')
        verified = read(base / arm / 'verified.json')
        model = manifest['model']
        for p in sorted((base / 'checkpoints' / model).iterdir()):
            if not p.is_dir(): continue
            step = str(int(p.name))
            files = sorted(f for f in p.rglob('*') if f.is_file())
            lines = ''.join(f'{f.relative_to(p).as_posix()}\t{digest(f)}\n' for f in files)
            actual = hashlib.sha256(lines.encode()).hexdigest()
            expected_sha = manifest['steps'].get(step, verified['steps'].get(step))
            checkpoints.append({'model': model, 'step': int(step), 'files': len(files), 'bytes': sum(f.stat().st_size for f in files),
                'reference': 'manifest.json' if step in manifest['steps'] else 'verified.json (historical local receipt)',
                'expected': expected_sha, 'actual': actual, 'match': expected_sha == actual})
    save('checkpoint_checks.json', checkpoints)
    adapter_checks = []
    for model, step in [('tb-r2s', '0080'), ('tb-r2b', '0060'), ('tb-r2a', '0080'), ('tb-r2c', '0080')]:
        p = base / 'checkpoints' / model / step
        with (p / 'adapter_model.safetensors').open('rb') as f:
            length = struct.unpack('<Q', f.read(8))[0]
            tensors = json.loads(f.read(length))
        tensor_values = [v for k, v in tensors.items() if k != '__metadata__']
        adapter_checks.append({'model': model, 'step': step, 'parameters': sum(int(np.prod(v['shape'])) for v in tensor_values),
            'dtypes': sorted({v['dtype'] for v in tensor_values}), 'adapter_file_bytes': (p / 'adapter_model.safetensors').stat().st_size,
            'adapter_config': read(p / 'adapter_config.json')})
    save('adapter_checks.json', adapter_checks)
    assert all(r['match'] for r in data_checks), 'Dataset hash mismatch'
    assert all(not r['mismatches'] for r in checks), 'Evaluation summary mismatch; inspect evaluation_checks.json'
    assert all(r['match'] for r in checkpoints), 'Checkpoint mismatch'
    assert all(not r['duplicates'] and not r['missing_ckpt100'] and not r['extra_qids'] for r in checks)
    assert digest(ROOT / 'whitepaper/whitepaper.md') == read(OUT / 'baseline.json')['original_sha256']
    summary = {'date': '2026-11-27', 'seed': SEED, 'resamples': N, 'evaluations_checked': len(checks),
        'evaluation_rows_checked': sum(r['n_rows'] for r in checks), 'checkpoint_directories_rehashed': len(checkpoints),
        'dataset_files_rehashed': len(data_checks), 'original_unchanged': True, 'new_model_runs': 0,
        'scope': 'Aggregate verification from saved per-query scores; raw ranking replay unavailable in this checkout.'}
    save('audit_summary.json', summary)
    print(json.dumps(summary, indent=2))
    make_figures(summaries, result_rows)

def make_figures(summaries, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    save('audit_environment.json', {'python': sys.version, 'numpy': np.__version__, 'matplotlib': matplotlib.__version__,
        'bootstrap_seed': SEED, 'bootstrap_resamples': N})
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(9, 4.6), layout='constrained')
    colors = ['#2563eb', '#0f766e', '#d97706', '#7c3aed']
    for arm, color in zip(['r2a', 'r2b', 'r2c', 'r2s'], colors):
        rr = sorted([r for r in summaries if r['key'].startswith(arm + '/step')], key=lambda r: r['step'])
        ax.plot([r['step'] for r in rr], [r['recall'] for r in rr], 'o-', label=arm.upper(), color=color)
    ax.set(xlabel='Checkpoint step (unequal training cost across arms)', ylabel='Development Recall@10', ylim=(0.2, 0.67))
    ax.legend(ncol=4); ax.grid(alpha=.2)
    fig.savefig(OUT / 'learning_curves.png', dpi=220); plt.close(fig)
    labels = ['Base single', 'R2s@80 single', 'R2s@80 width 3', 'R2a@80 messaging', 'R2c@80 coordinator', 'R2b@60 fork', 'R2b@60 width 3', 'R2b@60 width 4']
    rr = [{r['label']: r for r in results}[l] for l in labels]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout='constrained')
    for ax, metric, title in zip(axes, ['recall', 'ndcg'], ['Recall@10', 'nDCG@10']):
        y = np.arange(len(rr))
        vals = np.array([r[metric] for r in rr])
        low = np.array([r[metric + '_low'] for r in rr]); high = np.array([r[metric + '_high'] for r in rr])
        ax.errorbar(vals, y, xerr=np.vstack([vals-low, high-vals]), fmt='o', capsize=3, color='#0f766e')
        ax.set(xlabel=title, xlim=(.12, .73), yticks=y, yticklabels=labels)
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    fig.savefig(OUT / 'development_intervals.png', dpi=220); plt.close(fig)

if __name__ == '__main__':
    main()
