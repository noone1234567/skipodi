from __future__ import print_function
import csv
import math
import os
import re
import sys
from collections import Counter

KERNEL = re.compile(r'\b(initialize|product|trial|advance|restart|residual|collect_kernel|pack|unpack)\s*\(')
MAIN = ('product', 'trial', 'advance')
METRICS = ('sm_efficiency', 'achieved_occupancy', 'dram_read_throughput', 'dram_write_throughput')


def records(path, required):
    mode = 'rb' if sys.version_info[0] == 2 else 'r'
    with open(path, mode) as src:
        header = []
        for row in csv.reader(src):
            row = [part.strip() for part in row]
            message = ' '.join(row)
            if re.search(r'ERR_NVGPUCTRPERM|no kernels were profiled|no permission|profiling is not supported|records? (?:were |was )?dropped', message, re.I):
                raise ValueError(message)
            if all(col in row for col in required):
                header = row
            elif header and len(row) == len(header):
                yield dict(zip(header, row))


def active_time(path, elapsed, iterations, gpus):
    calls = Counter()
    seconds = 0.0
    units = {'': 1e-6, 'us': 1e-6, 'ns': 1e-9, 'ms': 1e-3, 's': 1.0}
    for row in records(path, ('Name', 'Time', 'Calls')):
        kernel = KERNEL.search(row['Name'])
        if kernel is None:
            continue
        value = re.match(r'^([0-9.eE+-]+)\s*(us|ns|ms|s)?$', row['Time'])
        if value is None:
            raise ValueError('Unrecognized nvprof kernel time: ' + row['Time'])
        seconds += float(value.group(1)) * units[value.group(2) or '']
        calls[kernel.group(1)] += int(row['Calls'])
    if (calls['initialize'] != 1 or calls['residual'] != 1 or
            calls['product'] != iterations or calls['trial'] != iterations or
            calls['advance'] + calls['restart'] != iterations or not calls['collect_kernel'] or
            (gpus == 2 and (not calls['pack'] or not calls['unpack']))):
        raise ValueError('Incomplete kernel timing in ' + path + ': ' + str(dict(calls)))
    pct = 100.0 * seconds / elapsed
    if not (0.0 < pct <= 100.01):
        raise ValueError('Inconsistent kernel time in ' + path)
    return 'solver_s=%.6f kernel_s=%.6f kernel_active_pct=%.2f' % (elapsed, seconds, pct)


def counters(path, iterations):
    values = {}
    for row in records(path, ('Kernel', 'Metric Name', 'Invocations', 'Avg')):
        match = KERNEL.search(row['Kernel'])
        metric = row['Metric Name']
        if match is None or match.group(1) not in MAIN or metric not in METRICS:
            continue
        if int(row['Invocations']) != 3:
            raise ValueError('Expected three sampled invocations for ' + metric + ' in ' + path)
        value = row['Avg']
        if not re.match(r'^[+]?\d', value):
            raise ValueError('Missing ' + metric + ' in ' + path + ': ' + value)
        values[match.group(1), metric] = value.replace(' ', '')
    for name in MAIN:
        if not all((name, metric) in values for metric in METRICS):
            raise ValueError('Incomplete counters for ' + name + ' in ' + path)
        sample = '79,394,709' if iterations == 788 else '152,762,1372'
        yield 'kernel=%s sampled_calls=%s %s' % (name, sample, ' '.join(
            '%s=%s' % (metric, values[name, metric]) for metric in METRICS))


def sm_sample(path):
    result = None
    for row in records(path, ('Kernel', 'Metric Name', 'Invocations', 'Avg')):
        kernel = KERNEL.search(row['Kernel'])
        if kernel is None or kernel.group(1) != 'product' or row['Metric Name'] != 'sm_efficiency':
            continue
        if result is not None or int(row['Invocations']) != 1:
            raise ValueError('Expected one product invocation in ' + path)
        value = row['Avg']
        if not value.endswith('%') or not 0 <= float(value[:-1]) <= 100:
            raise ValueError('Invalid sm_efficiency in ' + path + ': ' + value)
        result = value
    if result is None:
        raise ValueError('Missing sm_efficiency in ' + path)
    return result


def main(jobdir, run, kind):
    m, n, gpus, repeat = run.split('_')
    expected = {('400', '600'): 788, ('800', '1200'): 1524,
                ('1200', '1800'): 2257, ('3200', '2400'): None}[m, n]
    if m in ('1200', '3200') and kind != 'timing':
        raise ValueError('This grid supports timing profiles only')
    with open(os.path.join(jobdir, 'solver.txt')) as src:
        rows = [dict(word.split('=', 1) for word in line.split())
                for line in src if line.startswith('mode=mpi_cuda ')]
    if len(rows) != 1:
        raise ValueError('Expected one solver result in ' + jobdir)
    row = rows[0]
    iterations = int(row['iterations'])
    if iterations < 1 or (expected is not None and iterations != expected):
        raise ValueError('Unexpected iteration count in ' + jobdir)
    required = {'M': m, 'N': n, 'procs': gpus, 'gpus': gpus, 'converged': '1'}
    if any(row.get(k) != v for k, v in required.items()):
        raise ValueError('Unexpected grid, GPU count or convergence in ' + jobdir)
    elapsed = float(row['time_s'])
    if not (elapsed > 0) or math.isinf(elapsed):
        raise ValueError('Invalid solver duration in ' + jobdir)
    for rank in range(int(gpus)):
        path = os.path.join(jobdir, 'rank%d.csv' % rank)
        prefix = '%s M=%s N=%s gpus=%s repeat=%s rank=%d' % (kind, m, n, gpus, repeat, rank)
        if kind == 'timing':
            print(prefix, active_time(path, elapsed, iterations, int(gpus)))
        elif kind == 'sm':
            step = 394 if m == '400' else 762
            print(prefix, 'kernel=product invocation=%d sm_efficiency=%s' % (step, sm_sample(path)))
        elif kind == 'counters':
            for result in counters(path, iterations):
                print(prefix, result)
        else:
            raise ValueError('Unknown profile type: ' + kind)


if __name__ == '__main__':
    try:
        main(*sys.argv[1:])
    except (ValueError, KeyError, IOError) as error:
        sys.exit(str(error))
