#!/usr/bin/env python3
"""Compare a night's model-bench results with the committed ones.

Usage: compare_bench.py [--set-aside FILE | --against-base] LABEL COMMITTED_DIR NEW_DIR [LABEL COMMITTED_DIR NEW_DIR ...]
       compare_bench.py --files-of TABLE DIR

Both directories hold per-table files that export_bench.py writes from a
benchmarks.json (`<table>-gufo.json`, `<table>-gufo-<mode>.json` for
multi-user tables). Prints the nightly report's benchmark section and exits 1
on a regression past the tolerance or on a speculative output that differs
from AR.

With --set-aside, the files of every single-user or multi-user table with a
regression move to NEW_DIR/first and FILE lists the tables to measure again, one
`INDEX CONFIG TABLE` line each (INDEX counts the LABEL groups from 0; CONFIG is
bench.json, the model's config, and TABLE a `run --table` id). The next
comparison keeps the best measurement of each value, from NEW_DIR,
NEW_DIR/first and NEW_DIR/again (an extra single-user or multi-user MTP
measurement).

With --against-base, COMMITTED_DIR holds the base bundle's files from the
same night instead of committed ones, and the section is titled accordingly.

--files-of prints the files in DIR that a measurement of TABLE writes.

The isolated one-user AR runs of a speculative multi-user table
(`multi-mixed-q4-gufo-ar.json`) are the completions that table is checked
against, not a speed row: they are not compared.
"""

import json
import re
import shutil
import sys
from pathlib import Path

# Relative tolerance per metric. AR repeats within about 1%; speculative tables
# (prefill included, which also injects the draft context) moved up to 6%
# between two runs of one binary.
AR_TOLERANCE = 0.03
SPECULATIVE_TOLERANCE = 0.08
LOADING_TOLERANCE = (0.15, 2.0)  # relative, or absolute seconds, whichever is larger
MEMORY_TOLERANCE_GIB = 0.5
# Earlier measurements of a table measured again, oldest first.
EARLIER = ('first', 'again')


def load(path):
    return json.loads(path.read_text())


def speculative(name):
    return 'drafter' in name or 'dflash2' in name or 'mtp' in name


def ar_control(name):
    """The one-user AR completions of a speculative multi-user table."""
    return re.fullmatch(r'multi-(mixed|repetition)(-mtp)?-.*-gufo-ar\.json', name) is not None


def row_metrics(name, rows):
    """(row, metric) -> (value, higher_is_better, tolerance check) for row-shaped tables."""
    for key, row in rows.items():
        if not isinstance(row, dict):
            continue
        for metric in ('pp', 'tg'):
            if isinstance(row.get(metric), (int, float)):
                spec = speculative(name)
                yield key, metric, row[metric], True, SPECULATIVE_TOLERANCE if spec else AR_TOLERANCE
        if isinstance(row.get('gib'), (int, float)):
            yield key, 'GiB', row['gib'], False, None
        if isinstance(row.get('ready_s'), (int, float)):
            yield key, 'ready s', row['ready_s'], False, None


def multi_metrics(data):
    # The decode rate benchmarks.json stores for each level (the mean of the
    # summed per-user decode rates), the value Gufo publishes.
    for key, value in data.get('_benchmarkValues', {}).items():
        if isinstance(value, (int, float)):
            yield f'{key} users', 'tok/s', value, True, SPECULATIVE_TOLERANCE


def table_of(name):
    """(config file, `run --table` id) of the model-bench run that wrote this file."""
    single = re.fullmatch(r'single-(ar|drafter-mtp|drafter)(?:-repetition)?-(\w+)-gufo\.json', name)
    multi = re.fullmatch(r'multi-(ar|mixed|repetition)(-mtp)?-(\w+)-gufo-(ar|dflash2|mtp)\.json', name)
    if single:
        kind, variant = single.groups()
        return 'bench.json', f'single-{kind}-{variant}'
    if multi:
        kind, mtp, variant, _ = multi.groups()
        if kind == 'ar':
            return 'bench.json', f'multi-ar-{variant}'
        # Mixed and repetition prompts, with their one-user AR controls, are the
        # workloads of the drafter tables.
        return 'bench.json', f'multi-drafter{mtp or ""}-{variant}'
    return None


def best(first, second):
    """Per value, the better of two measurements of one table. A row that failed
    a later time keeps its earlier value."""
    merged = dict(second)
    for key, (value, higher, tolerance) in first.items():
        if key not in merged:
            merged[key] = (value, higher, tolerance)
            continue
        other = merged[key][0]
        better = value > other if higher else value < other
        if better:
            merged[key] = (value, higher, tolerance)
    return merged


def metrics(name, data):
    if ar_control(name):
        return {}
    if 'rows' in data:
        return {(row, metric): rest for row, metric, *rest in row_metrics(name, data['rows'])}
    return {(row, metric): rest for row, metric, *rest in multi_metrics(data)}


def regressed(metric, old, new, higher, tolerance):
    if metric == 'GiB':
        return new - old > MEMORY_TOLERANCE_GIB
    if metric == 'ready s':
        relative, absolute = LOADING_TOLERANCE
        return new - old > max(old * relative, absolute)
    change = (new - old) / old if old else 0
    return change < -tolerance if higher else change > tolerance


def exactness(new_dir):
    """Speculative completions that differ from AR, from single and multi tables."""
    problems, checked = [], 0
    for path in sorted(new_dir.glob('single-*-gufo.json')):
        name = path.name
        if not speculative(name) or 'repetition' in name:
            continue
        ar_path = new_dir / re.sub(r'^single-drafter(-mtp)?-', 'single-ar-', name)
        if not ar_path.exists():
            continue
        spec_rows, ar_rows = load(path)['rows'], load(ar_path)['rows']
        for depth, row in spec_rows.items():
            if depth not in ar_rows:
                continue
            # A table measured again keeps one hash per repetition; compare the
            # repetitions both tables ran, and only those that read the same
            # cached prefix. A speculative run usually caches one token less
            # than AR (it re-reads the last one), and a prefill split at another
            # token need not round alike: main gives the same AR/drafter
            # difference on v0.44's prompts. The multi-user tables check each
            # cohort against an AR control on the same cache state.
            pairs = [(spec, ar) for spec, ar in zip(row.get('counts', []), ar_rows[depth].get('counts', []))
                     if (spec.get('cache_n'), spec.get('prompt_n')) == (ar.get('cache_n'), ar.get('prompt_n'))]
            if not pairs:
                continue
            checked += 1
            if any(spec.get('completion_sha256') != ar.get('completion_sha256') for spec, ar in pairs):
                problems.append(f'{name} depth {depth}')
    for path in sorted(new_dir.glob('multi-*-gufo-*.json')):
        for key, result in load(path).get('results', {}).items():
            for case, data in result.get('cases', {}).items():
                if 'matchesC1' in data:
                    checked += 1
                    if not data['matchesC1']:
                        problems.append(f'{path.name} {key} users {case}')
    return checked, problems


def files_of(table, directory):
    return sorted(path for path in directory.glob('*-gufo*.json') if (table_of(path.name) or (None, None))[1] == table)


def main(args):
    if args[:1] == ['--files-of']:
        if len(args) != 3:
            sys.exit(__doc__)
        for path in files_of(args[1], Path(args[2])):
            print(path)
        return 0
    set_aside, against_base = None, False
    if args[:1] == ['--set-aside']:
        set_aside, args = Path(args[1]), args[2:]
    elif args[:1] == ['--against-base']:
        against_base, args = True, args[1:]
    if not args or len(args) % 3:
        sys.exit(__doc__)
    failed, retry = False, []
    print('### Short-context benchmarks\n' if against_base else '### Benchmarks\n')
    against = ('the base bundle, measured the same night' if against_base else 'the committed benchmarks.json')
    print(f'Against {against}. Tolerance: {AR_TOLERANCE:.0%} for single-user AR, '
          f'{SPECULATIVE_TOLERANCE:.0%} for speculative and multi-user tables, '
          f'{LOADING_TOLERANCE[0]:.0%} or {LOADING_TOLERANCE[1]:.0f} s for loading, '
          f'{MEMORY_TOLERANCE_GIB} GiB for memory.\n')
    groups = zip(args[::3], map(Path, args[1::3]), map(Path, args[2::3]))
    for index, (label, committed, new) in enumerate(groups):
        regressions, improvements, missing, compared, measured_twice = [], [], [], 0, []
        regressed_tables = set()
        # A table measured again that no longer writes one of its artifacts keeps an
        # earlier measurement rather than reporting the table as not measured.
        for earlier in EARLIER[::-1]:
            for path in sorted((new / earlier).glob('*-gufo*.json')):
                if not (new / path.name).exists():
                    shutil.copy(path, new / path.name)
        for path in sorted(new.glob('*-gufo*.json')):
            reference = committed / path.name
            if not reference.exists():
                missing.append(path.name)
                continue
            before, after = metrics(path.name, load(reference)), metrics(path.name, load(path))
            if against_base:
                # The base bundle is measured as often as the head: keep its best too.
                for earlier in EARLIER:
                    if (committed / earlier / path.name).exists():
                        before = best(metrics(path.name, load(committed / earlier / path.name)), before)
            measured = [new / earlier / path.name for earlier in EARLIER]
            measured = [earlier for earlier in measured if earlier.exists()]
            for earlier in measured:
                after = best(metrics(path.name, load(earlier)), after)
            if measured:
                measured_twice.append((path.name, len(measured) + 1))
            for key, (value, higher, tolerance) in after.items():
                if key not in before:
                    continue
                compared += 1
                old = before[key][0]
                change = (value - old) / old * 100 if old else 0
                line = f'| {path.stem} | {key[0]} | {key[1]} | {old:g} | {value:g} | {change:+.1f}% |'
                if regressed(key[1], old, value, higher, tolerance):
                    regressions.append(line)
                    if table_of(path.name):
                        regressed_tables.add(table_of(path.name))
                elif regressed(key[1], value, old, higher, tolerance):
                    improvements.append(line)
        checked, problems = exactness(new)
        expected = {p.name for p in committed.glob('*-gufo*.json')}
        not_run = sorted(expected - {p.name for p in new.glob('*-gufo*.json')})
        verdict = 'regressed' if regressions or problems or not_run else 'within tolerance'
        print(f'#### {label}: {verdict}\n')
        print(f'{compared} values compared; {checked} speculative completions checked against AR, '
              f'{len(problems)} differ.\n')
        if against_base:
            # run.sh measures every short table twice on each side by design.
            if measured_twice:
                print('Each table measured twice on each side, keeping the best value.\n')
        elif measured_twice:
            print('Measured again after a first regression, keeping the best value: '
                  + ', '.join(f'`{name}` ({count} times)' for name, count in measured_twice) + '\n')
        before_label = 'Base' if against_base else 'Committed'
        header = f'| Table | Row | Metric | {before_label} | Tonight | Change |\n| --- | --- | --- | ---: | ---: | ---: |'
        if regressions:
            print('Regressions:\n\n' + header + '\n' + '\n'.join(regressions) + '\n')
        if improvements:
            print('Improvements past the tolerance:\n\n' + header + '\n' + '\n'.join(improvements) + '\n')
        if problems:
            print('Speculative output differs from AR: ' + ', '.join(f'`{p}`' for p in problems) + '\n')
        if not_run:
            print('Tables not measured: ' + ', '.join(f'`{name}`' for name in not_run) + '\n')
        if missing:
            print('Nothing committed to compare: ' + ', '.join(f'`{name}`' for name in missing) + '\n')
        failed |= bool(regressions or problems or not_run)
        # AR tables first: the speculative multi-user tables check against their C1 outputs.
        def ar_first(entry):
            config, table = entry
            return table.split('-')[1] != 'ar', entry
        for config, table in sorted(regressed_tables, key=ar_first):
            if not set_aside:
                break
            retry.append(f'{index} {config} {table}')
            (new / 'first').mkdir(exist_ok=True)
            for path in files_of(table, new):
                shutil.move(path, new / 'first' / path.name)
    if set_aside:
        set_aside.write_text(''.join(line + '\n' for line in retry))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
