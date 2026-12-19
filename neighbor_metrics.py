"""Original neighborhood comparison functions from the research code.

Extracted from the R2D feature reference carried in the five-channel
R2H release. Both snapshots expose a nodes set and adjacency mapping.
The surrounding data loading and production orchestration are omitted.
"""


def require(condition, code):
    if not condition:
        raise AssertionError(code)


def neighbor_values(before: set, after: set):
    keep = len(before & after)
    old = len(before)
    now = len(after)
    union = old + now - keep
    return {
        'prior_count': old,
        'current_count': now,
        'retained_count': keep,
        'lost_count': old - keep,
        'gained_count': now - keep,
        'net_count_change': now - old,
        'turnover': 1 - keep / union if union else None,
        'retention': keep / old if old else None,
        'both_empty': int(union == 0),
        'prior_empty': int(old == 0),
        'current_empty': int(now == 0),
    }


def firm_features(i, current, prior, missing_bank=False, common_nodes=None):
    """Availability is not stability. Undefined turnover remains None, not zero."""
    cur = int(i in current.nodes)
    prev = None if missing_bank else int(i in prior.nodes)
    result = {
        'current_available': cur,
        'prior_available': prev,
        'prior_bank_missing': int(missing_bank),
        'pair_observed': int(bool(cur and prev and (not missing_bank))),
    }
    if missing_bank:
        reason = 'PRIOR_BANK_MISSING'
    elif not cur and not prev:
        reason = 'BOTH_CHANNELS_UNAVAILABLE'
    elif not cur:
        reason = 'CURRENT_CHANNEL_UNAVAILABLE'
    elif not prev:
        reason = 'PRIOR_CHANNEL_UNAVAILABLE'
    else:
        reason = 'OBSERVED'
    result['availability_state'] = reason
    metric_names = list(neighbor_values(set(), set()))
    for scope in ('all', 'common'):
        for k in metric_names:
            result[scope + '_' + k] = None
    for k in ('gained_touching_entered', 'lost_touching_exited', 'gained_common', 'lost_common'):
        result[k] = None
    if reason != 'OBSERVED':
        return result
    a = prior.adjacency[i]
    b = current.adjacency[i]
    common = prior.nodes & current.nodes if common_nodes is None else common_nodes
    full = neighbor_values(a, b)
    restricted = neighbor_values(a & common, b & common)
    result.update({'all_' + k: v for k, v in full.items()})
    result.update({'common_' + k: v for k, v in restricted.items()})
    result['gained_touching_entered'] = len(b - a - common)
    result['lost_touching_exited'] = len(a - b - common)
    result['gained_common'] = len(b - a & common)
    result['lost_common'] = len(a - b & common)
    require(
        result['gained_common'] + result['gained_touching_entered'] == full['gained_count'],
        'FIRM_GAIN_PARTITION',
    )
    require(
        result['lost_common'] + result['lost_touching_exited'] == full['lost_count'],
        'FIRM_LOSS_PARTITION',
    )
    return result
