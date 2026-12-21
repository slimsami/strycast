#!/usr/bin/env python3
"""Write a model's bench.json with the nightly's depth and user limits.

Usage: short_config.py BENCH_JSON DESTINATION MAX_DEPTH [MAX_USERS]

DESTINATION keeps every table of BENCH_JSON with single-user depths up to
MAX_DEPTH and, when given, concurrency levels up to MAX_USERS. Depths past a
table's context run with its `long_context`; the nightly measures none, so
the key goes too.
"""

import json
import sys


def main(args):
    if len(args) not in (3, 4):
        sys.exit(__doc__)
    source, destination, max_depth = args[:3]
    max_users = int(args[3]) if len(args) == 4 else None
    config = json.load(open(source))
    for table in config['tables'].values():
        if 'depths' in table:
            table['depths'] = [depth for depth in table['depths'] if depth <= int(max_depth)]
            table.pop('long_context', None)
        if max_users is not None and 'concurrency' in table:
            table['concurrency'] = [users for users in table['concurrency'] if users <= max_users]
    with open(destination, 'w') as file:
        json.dump(config, file, indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
