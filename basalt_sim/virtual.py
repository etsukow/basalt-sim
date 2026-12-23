"""Profile contract for a virtual two-device Basalt session."""
from .core import hardware, fields, require, number


def runtime_profile(profile, resident_mib):
    free = hardware(profile, resident_mib)
    devices = profile['devices']
    fields(devices, 'main side cpu link')
    fields(resident_mib, 'main side cpu')
    rates = {}
    memory = {}
    for key in ('main', 'side', 'cpu'):
        row = devices[key]
        fields(row, 'capacity_mib rate', 'description')
        rates[key] = number(row['rate'], positive=True)
        memory[key] = number(row['capacity_mib'], integer=True, positive=True)
        require(memory[key] < 2**40, 'capacity out of range')
    fields(devices['link'], 'gb_s', 'description')
    rates['link'] = number(devices['link']['gb_s'], positive=True)
    require(all(.001 <= v <= 10000 for v in rates.values()), 'rate out of range')
    return dict(rates=rates, capacity_mib=memory, free_mib=free)


def decode_report(done, report):
    """Treat the first generated token as part of prompt latency for rate comparisons."""
    require(done['finish'] == 'length', 'incomplete simulation')
    require(done['windows'] == report['windows'] and report['layers'] == 28 * done['windows'],
            'inconsistent session counters')
    require(report['launches'].get('embed_streams', 0) == done['windows'],
            'missing verify launches')
    ms = number(done['decode_ms'], positive=True)
    count = number(done['generated'], positive=True, integer=True)
    require(count >= 2, 'at least two generated tokens required')
    return dict(simulation=True, synthetic_tokens=True,
                estimated_decode_tps=round((count - 1) * 1000 / ms, 3),
                engine=done, runtime=report)
