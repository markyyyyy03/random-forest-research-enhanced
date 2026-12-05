"""Reconstruct and verify the supplied education_incident_v1 simulated fields.

The original 66-column source-derived data are never regenerated or modified.
"""
from pathlib import Path
import hashlib
import json
import math
import pandas as pd


def reproducible_fraction(seed, synthetic_id, field):
    digest = hashlib.sha256(f'{seed}|{synthetic_id}|{field}'.encode('utf-8')).digest()
    return (int.from_bytes(digest[:8], 'big') >> 11) / (2 ** 53)


def simulated_value(seed, synthetic_id, field):
    value = reproducible_fraction(seed, synthetic_id, field)
    if field.startswith('edu_privacy_awareness_'):
        return 1 + math.floor(5 * value)
    if field.startswith('edu_ethics_scenario_'):
        return 'ABCD'[math.floor(4 * value)]
    if field == 'edu_incident_past_12_months':
        return 'Yes' if value < .25 else 'No'
    raise ValueError('Unknown simulation field: ' + field)


def verify_questionnaire(data_dir):
    fields = [f'edu_privacy_awareness_{i:02d}' for i in range(1, 8)] + [f'edu_ethics_scenario_{i:02d}' for i in range(1, 4)] + ['edu_incident_past_12_months']
    records = []
    for i in range(1, 5):
        path = Path(data_dir) / f'synthetic_dataset_{i:02d}.xlsx'
        record = {'dataset': path.name, 'legacy_seed_reported': 2026112000 + i, 'questionnaire_seed': 2026112100 + i, 'status': 'failed'}
        try:
            frame = pd.read_excel(path, sheet_name='Data')
            required = ['synthetic_id', 'edu_questionnaire_seed', 'edu_questionnaire_generation_version', 'edu_questionnaire_is_simulated'] + fields
            missing = sorted(set(required) - set(frame.columns))
            if missing:
                raise ValueError('Required fields absent: ' + ', '.join(missing))
            seed = record['questionnaire_seed']
            metadata_ok = bool(frame['edu_questionnaire_seed'].eq(seed).all() and frame['edu_questionnaire_generation_version'].eq('education_incident_v1').all() and frame['edu_questionnaire_is_simulated'].astype(str).str.lower().isin(['true', '1']).all())
            mismatches = []
            checked = 0
            for row in frame.to_dict('records'):
                for field in fields:
                    expected = simulated_value(seed, str(row['synthetic_id']), field)
                    checked += 1
                    if row[field] != expected:
                        mismatches.append({'field': field, 'source_row': checked // len(fields)})
            record.update(status='verified' if metadata_ok and not mismatches else 'mismatch', rows=len(frame), checked_fields=checked, mismatch_count=len(mismatches), metadata_matches=metadata_ok, incident_yes=int(frame['edu_incident_past_12_months'].eq('Yes').sum()), incident_no=int(frame['edu_incident_past_12_months'].eq('No').sum()), input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
        records.append(record)
    return {'method': 'SHA-256 of UTF-8 seed|synthetic_id|field_name, first64bits >>11 divided by2^53', 'questionnaire_protocol': 'education_incident_v1', 'records': records, 'all_verified': all(row['status'] == 'verified' for row in records), 'checked_fields': sum(row.get('checked_fields', 0) for row in records), 'legacy_generation_status': 'Documented seeds and Chow–Liu procedure only; full legacy generation cannot be independently reproduced from this package because the original India workbook and generation builder are absent.', 'scope': 'Reconstructs only eleven appended simulated response fields per record. It does not validate legacy source fidelity or real-world predictive validity.'}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent / 'data')
    args = parser.parse_args()
    result = verify_questionnaire(args.data_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(0 if result['all_verified'] else 1)
