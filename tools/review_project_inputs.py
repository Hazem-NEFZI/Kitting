#!/usr/bin/env python3
"""Read the supplied project/TP archives, hash every entry, and check CSV evidence.

Does not extract or execute MATLAB code or manipulate the robot/camera.
PDF text extraction needs the installed pdftotext command.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import zipfile


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def pdf_summary(data):
    result = subprocess.run(['pdftotext', '-layout', '-', '-'], input=data,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    text = result.stdout.decode('utf-8', errors='replace')
    return {'pages': text.count('\f'), 'text_characters': len(text),
            'text_sha256': sha256(result.stdout)}


def csv_summary(data):
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    if not rows:
        raise ValueError('Empty exported CSV')
    for row in rows:
        if any(not math.isfinite(float(value)) for value in row.values()):
            raise ValueError('Nonfinite exported CSV value')
    result = {'rows': len(rows), 'first': rows[0], 'last': rows[-1]}
    time_key = next((key for key in ('time_s', 'Time_s') if key in rows[0]), None)
    if time_key:
        times = [float(row[time_key]) for row in rows]
        result['time_strictly_increasing'] = all(b > a for a, b in zip(times, times[1:]))
    rms_key = next((key for key in ('image_rms_px', 'Pixel_RMS') if key in rows[0]), None)
    if rms_key:
        result['first_below_px_s'] = {
            str(threshold): next((float(row[time_key]) for row in rows
                                  if float(row[rms_key]) < threshold), None)
            for threshold in (1, 0.1, 0.01)}
    if 'visible_features' in rows[0]:
        result['visible_feature_counts'] = sorted({int(row['visible_features']) for row in rows})
        result['first_below_1px_at_or_after_4_2_s'] = next((float(row['time_s']) for row in rows
            if float(row['time_s']) >= 4.2 and float(row['image_rms_px']) < 1), None)
    return result


def audit(directory):
    source = directory/'Project-3A.pdf'
    pdf = source.read_bytes()
    result = {'schema': 1, 'scope': 'Supplied inputs only; source review and exported-data checks',
              'matlab_rerun': False, 'real_camera_validated': False,
              'project_brief': dict(path=str(source), sha256=sha256(pdf), **pdf_summary(pdf)),
              'archives': {}}
    for name in ('Personal_Project', 'TP2', 'TP3', 'TP4'):
        path = directory/(name+'.zip')
        entry = {'path': str(path), 'sha256': sha256(path.read_bytes()), 'files': {}}
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                if item.is_dir():
                    continue
                relative = Path(item.filename)
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Unsafe archive path: '+item.filename)
                data = archive.read(item)
                record = {'bytes': len(data), 'sha256': sha256(data)}
                if relative.suffix.lower() == '.pdf':
                    record['pdf'] = pdf_summary(data)
                elif relative.suffix.lower() == '.csv':
                    record['csv'] = csv_summary(data)
                elif relative.suffix.lower() == '.m':
                    record['source_lines'] = len(data.decode('utf-8', errors='replace').splitlines())
                entry['files'][item.filename] = record
        result['archives'][name] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path.home()/'Downloads')
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parents[1]/'docs/project_review/input_audit.json')
    args = parser.parse_args()
    result = audit(args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temporary.replace(args.output)
    print(args.output)
    for name, entry in result['archives'].items():
        print(name, len(entry['files']), 'files inventoried')


if __name__ == '__main__':
    main()
