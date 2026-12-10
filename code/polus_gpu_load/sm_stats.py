import re
import sys
from collections import defaultdict


KERNELS = ('product', 'trial', 'advance')


def read_trace(path):
    rows = {name: {} for name in KERNELS}
    seen = set()
    with open(path) as src:
        header = re.match(r'^sms=(\d+) blocks=(\d+) iteration=1129$', src.readline().strip())
        if not header:
            raise ValueError('invalid trace header or iteration')
        sms, blocks = map(int, header.groups())
        if min(sms, blocks) < 1:
            raise ValueError('invalid SM or block count')
        if src.readline().split() != 'kernel block sm_begin sm_end start_ns end_ns'.split():
            raise ValueError('invalid column names')
        for line_num, line in enumerate(src, 3):
            fields = line.split()
            if len(fields) != 6 or fields[0] not in rows:
                raise ValueError('invalid trace row at line %d' % line_num)
            name = fields[0]
            block, sm, last_sm, start, end = map(int, fields[1:])
            if not 0 <= block < blocks or block in rows[name]:
                raise ValueError('invalid or duplicate block at line %d' % line_num)
            if sm < 0 or sm != last_sm or not 0 <= start <= end:
                raise ValueError('invalid interval or changed SM at line %d' % line_num)
            rows[name][block] = (sm, start, end)
            seen.add(sm)
    if len(seen) > sms:
        raise ValueError('trace contains more distinct SMs than the device')
    if any(len(kernel) != blocks for kernel in rows.values()):
        raise ValueError('incomplete block records')
    return sms, blocks, rows


def summarize(rows, sms):
    first = min(start for sm, start, end in rows)
    last = max(end for sm, start, end in rows)
    events = []
    seen = set()
    zero = 0
    for sm, start, end in rows:
        seen.add(sm)
        if start == end:
            zero += 1
        else:
            events.extend(((start, sm, 1), (end, sm, -1)))
    if not events:
        raise ValueError('all intervals have zero duration')
    blocks_on_sm = defaultdict(int)
    previous = first
    live = peak = area = 0
    for time, sm, change in sorted(events):
        if time > previous:
            area += live * (time - previous)
            peak = max(peak, live)
            previous = time
        if blocks_on_sm[sm] == 0:
            live += 1
        blocks_on_sm[sm] += change
        if blocks_on_sm[sm] == 0:
            live -= 1
    mean = float(area) / (last - first)
    return len(seen), peak, mean, 100.0 * mean / sms, last - first, zero


def main(path):
    sms, blocks, rows = read_trace(path)
    lines = []
    for name in KERNELS:
        sm_seen, peak, mean, pct, window, zero = summarize(rows[name].values(), sms)
        lines.append('kernel=%s sms=%d blocks=%d iteration=1129 sm_seen=%d sm_peak=%d '
                     'sm_mean=%.2f sm_mean_pct=%.2f window_ns=%d zero_ns_blocks=%d' %
                     (name, sms, blocks, sm_seen, peak, mean, pct, window, zero))
    sys.stdout.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: sm_stats.py TRACE')
    try:
        main(sys.argv[1])
    except (IOError, ValueError) as error:
        sys.exit('%s: %s' % (sys.argv[1], error))
