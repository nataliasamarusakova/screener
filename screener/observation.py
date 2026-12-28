"""Shared candidate journal transition rules for storage and state merge."""
import json

def canonical(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)

def base_projection(row):
    result = {k:v for k,v in row.items() if k not in {'diagnostics_phase','diagnostics_collected_at','available_at','diagnostics_completeness','symbols'}}
    result['symbols'] = [{k:v for k,v in s.items() if k not in {'market_dynamics','market_context','context_15m','context_15m_collected_at'}} for s in row['symbols']]
    return canonical(result)

def reconcile(previous, incoming):
    if canonical(previous) == canonical(incoming):
        return previous
    phases = previous.get('diagnostics_phase'), incoming.get('diagnostics_phase')
    if set(phases) == {'BASE','POST_NOTIFICATION'} and base_projection(previous) == base_projection(incoming):
        return incoming if phases[1] == 'POST_NOTIFICATION' else previous
    if phases == ('POST_NOTIFICATION', 'POST_NOTIFICATION') and base_projection(previous) == base_projection(incoming):
        def semantic(row):
            def strip(value):
                if isinstance(value, dict):
                    return {k: strip(v) for k,v in value.items() if k not in {'available_at','diagnostics_collected_at','computed_at'}}
                if isinstance(value, list):
                    return [strip(v) for v in value]
                return value
            return canonical(strip(row))
        if semantic(previous) == semantic(incoming):
            return min((previous, incoming), key=lambda r: (r.get('available_at') or '', canonical(r)))
    raise ValueError('Conflicting candidate observations: incompatible payloads')
