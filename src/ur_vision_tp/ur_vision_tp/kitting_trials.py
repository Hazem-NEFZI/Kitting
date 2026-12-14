"""One supervised upright-bottle trial at a time, with physical outcome reporting."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import uuid

ROOT = Path.home()/'ros2_tp_ws'


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def observation(pick='unknown', place='unknown', placement_error_mm=None, notes=''):
    if pick not in ('yes', 'no', 'unknown') or place not in ('yes', 'no', 'unknown'):
        raise ValueError('Use yes/no/unknown for physical outcomes')
    if place == 'yes' and pick == 'no':
        raise ValueError('A successful placement cannot accompany a failed pickup')
    if placement_error_mm is not None and (not math.isfinite(placement_error_mm) or placement_error_mm < 0):
        raise ValueError('Placement error must be a finite nonnegative measured distance')
    return dict(pick=pick, place=place, placement_error_mm=placement_error_mm,
                notes=notes, source='human_observation',
                recorded_utc=datetime.now(timezone.utc).isoformat())


def records(session):
    rows = []
    for path in sorted(Path(session).glob('*/attempt.json')):
        directory = path.parent
        attempt = json.loads(path.read_text())
        report = json.loads((directory/'run.json').read_text()) if (directory/'run.json').exists() else {}
        seen = json.loads((directory/'observation.json').read_text()) if (directory/'observation.json').exists() else {}
        outcome = report.get('outcome', 'missing_run_report')
        executed_attempt = bool(attempt['execute_requested']) and outcome not in ('preview_only', 'cancelled')
        completed = outcome == 'completed_unverified_grasp'
        verified = seen.get('pick') in ('yes', 'no') and seen.get('place') in ('yes', 'no')
        align = [e['error_mm'] for e in report.get('events', []) if e.get('action') == 'visual_alignment' and 'error_mm' in e]
        rows.append(dict(trial=directory.name, item=attempt['item'], method=attempt['method'],
                         execute_requested=attempt['execute_requested'], attempted=executed_attempt,
                         outcome=outcome, run_elapsed_s=report.get('elapsed_s'),
                         sequence_elapsed_s=report.get('sequence_elapsed_s'),
                         pick=seen.get('pick', 'unknown'), place=seen.get('place', 'unknown'),
                         physical_result_reported=verified,
                         human_reported_success=completed and verified and seen['pick']=='yes' and seen['place']=='yes',
                         placement_error_mm=seen.get('placement_error_mm'),
                         final_alignment_xy_error_mm=align[-1] if align else None,
                         failure=report.get('failure'), notes=seen.get('notes', '')))
    return rows


def export_summary(session):
    session = Path(session); rows = records(session)
    summary = dict(total_records=len(rows), methods={})
    for method in sorted({r['method'] for r in rows}):
        subset = [r for r in rows if r['method']==method and r['attempted']]
        successes = sum(r['human_reported_success'] for r in subset)
        summary['methods'][method] = dict(attempts=len(subset),
            controller_completed=sum(r['outcome']=='completed_unverified_grasp' for r in subset),
            physical_results_reported=sum(r['physical_result_reported'] for r in subset),
            human_reported_successes=successes,
            human_reported_success_fraction_of_attempts=successes/len(subset) if subset else None,
            missing_run_reports=sum(r['outcome']=='missing_run_report' for r in subset))
    if rows:
        with (session/'trials.csv').open('w', newline='') as stream:
            writer=csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_json(session/'summary.json', summary)
    return summary


def ask_observation():
    def answer(question):
        while True:
            value = input(question+' [y/n/Enter=unknown]: ').strip().lower()
            if value in ('y','n',''):
                return {'y':'yes','n':'no','':'unknown'}[value]
    pick = answer('Did the bottle lift successfully?')
    place = 'no' if pick == 'no' else answer('Was it placed upright at the intended destination?')
    while True:
        raw = input('Measured horizontal placement error in mm (Enter if not measured): ').strip()
        try:
            error = float(raw) if raw else None
            return observation(pick,place,error,input('Notes (Enter to skip): ').strip())
        except ValueError as exc:
            print(exc)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, default=ROOT/'tp_data/vision/trials/bottle_upright')
    sub=parser.add_subparsers(dest='command', required=True)
    run=sub.add_parser('run')
    run.add_argument('--execute', action='store_true', help='Execute ONE trial after the existing MOVE confirmation')
    run.add_argument('--search-memory', type=Path, help='Fresh separate-view scene; current camera must see bottle')
    run.add_argument('--method', choices=['visual-align','open-loop'], default='visual-align')
    run.add_argument('--item', choices=['bottle'], default='bottle', help='Only upright bottle execution is currently implemented')
    run.add_argument('--recipe', type=Path, default=ROOT/'tp_data/vision/kitting/recipe_horizontal.json')
    record=sub.add_parser('record')
    record.add_argument('--trial', required=True)
    record.add_argument('--pick', choices=['yes','no','unknown'], default='unknown')
    record.add_argument('--place', choices=['yes','no','unknown'], default='unknown')
    record.add_argument('--placement-error-mm', type=float)
    record.add_argument('--notes', default='')
    sub.add_parser('summary')
    args=parser.parse_args(argv)
    args.session=args.session.expanduser().resolve(); args.session.mkdir(parents=True, exist_ok=True)
    try:
        if args.command=='run':
            trial=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
            directory=args.session/trial;directory.mkdir()
            write_json(directory/'attempt.json',dict(item=args.item,method=args.method,
                       execute_requested=args.execute, recipe=str(args.recipe.expanduser().resolve())))
            print('Trial: '+trial, flush=True)
            from .kitting import main as kitting_main
            command=['--recipe',str(args.recipe.expanduser()),'run','--horizontal-plane',
                     '--trial-report',str(directory/'run.json')]
            if args.search_memory is not None:command.extend(['--search-memory',str(args.search_memory.expanduser())])
            if args.method=='visual-align':command.append('--visual-align')
            if args.execute:command.append('--execute')
            result=kitting_main(command)
            # Motion has ended and controller cleanup completed before any prompt.
            report=json.loads((directory/'run.json').read_text())
            if any(e.get('action')=='grip' for e in report.get('events', [])) and sys.stdin.isatty():
                try:
                    write_json(directory/'observation.json',ask_observation())
                except (EOFError,KeyboardInterrupt):
                    print('\nPhysical result remains unreported; use record later.')
            print(json.dumps(export_summary(args.session),indent=2))
            print('Saved trial and CSV: '+str(args.session))
            return result
        if args.command=='record':
            if not re.fullmatch(r'[A-Za-z0-9_-]+', args.trial):raise ValueError('Invalid trial ID')
            directory=args.session/args.trial
            if not (directory/'attempt.json').is_file():raise ValueError('Unknown trial ID')
            write_json(directory/'observation.json',observation(args.pick,args.place,args.placement_error_mm,args.notes))
        print(json.dumps(export_summary(args.session),indent=2))
        return 0
    except (OSError,ValueError,KeyError,RuntimeError) as exc:
        print('TRIAL LOG STOPPED: '+str(exc),file=sys.stderr)
        return 2
