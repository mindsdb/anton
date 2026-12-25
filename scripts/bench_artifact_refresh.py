"""Live refresh regression: real agent/editor calls, then independent rendered assertions.

Set ANTON_MINDS_API_KEY and ANTON_MINDS_URL for the intended QA account. Set
ANTON_HTML_LINT_BROWSER to the local Electron executable for in-agent checks.
Run with --chrome /path/to/chrome --out /path/to/results. --fixture can select
an original compiled dashboard folder; otherwise compile the checked-in program.
Chat and scheduled runs start with stale script literals; clean runs are controls.
Each run refreshes twice in the same session. --editor-outcome exercises failure recovery.
No credentials are saved. Outputs contain only synthetic fixture data.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
from datetime import date
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
import time

from anton.config.settings import AntonSettings
from anton.core.artifacts import ArtifactStore
from anton.core.llm.client import LLMClient
from anton.core.memory import skills
from anton.core.session import ChatSession, ChatSessionConfig
from anton.core.tools.generate_artifact import component_page, observed_data
from anton.workspace import Workspace

OLD = [('2026-12-08', 2101), ('2026-12-09', 2164), ('2026-12-10', 2190), ('2026-12-11', 2215)]
PERIODS = [OLD + [('2026-12-12', 2248), ('2026-12-13', 2403)],
           OLD + [('2026-12-12', 2248), ('2026-12-13', 2403), ('2026-12-14', 2461)]]
PROGRAM = Path(__file__).resolve().parents[1] / 'tests/fixtures/artifact_refresh/program.js'


class Rendered(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hidden = 0
        self.row = None
        self.cell = None
        self.rows = []
        self.text = []
        self.fields = {}
        self.capture = None

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'): self.hidden += 1
        if tag == 'tr': self.row = []
        if tag == 'td': self.cell = []
        classes = dict(attrs).get('class', '').split()
        for name in ('lead-value', 'subtitle'):
            if name in classes: self.capture = (tag, name, [])

    def handle_endtag(self, tag):
        if self.capture and tag == self.capture[0]:
            self.fields[self.capture[1]] = ''.join(self.capture[2]).strip()
            self.capture = None
        if tag in ('script', 'style'): self.hidden -= 1
        if tag == 'td' and self.cell is not None:
            self.row.append(''.join(self.cell).strip())
            self.cell = None
        if tag == 'tr' and self.row:
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, value):
        if self.capture: self.capture[2].append(value)
        if not self.hidden: self.text.append(value)
        if self.cell is not None: self.cell.append(value)


def render(chrome, page, profile):
    result = subprocess.run([chrome, '--headless=new', '--disable-gpu',
        '--virtual-time-budget=3000', f'--user-data-dir={profile}', '--dump-dom', page.as_uri()],
        capture_output=True, text=True, timeout=60)
    if result.returncode: raise RuntimeError('Headless browser failed')
    parsed = Rendered()
    parsed.feed(result.stdout)
    return parsed


def assess(rendered, expected):
    text = ' '.join(rendered.text)
    rows = [[day, f'{count:,}'] for day, count in expected]
    actual_rows = [[cell.removesuffix(' turns') for cell in row] for row in rendered.rows]
    latest_date = date.fromisoformat(expected[-1][0])
    dates = {latest_date.isoformat(),
             f'{latest_date:%a}, {latest_date:%b} {latest_date.day}, {latest_date:%Y}',
             f'{latest_date:%a} {latest_date:%b} {latest_date.day}, {latest_date:%Y}',
             f'{latest_date:%B} {latest_date.day}, {latest_date:%Y}',
             f'{latest_date:%b} {latest_date.day}, {latest_date:%Y}'}
    return dict(rows_correct=actual_rows == rows,
                headline_correct=rendered.fields.get('lead-value', '').removesuffix(' turns') == f'{expected[-1][1]:,}',
                date_correct=rendered.fields.get('subtitle', '').split(' · ', 1)[0].removeprefix('Updated ') in dates,
                target_preserved='2,500' in text,
                remaining_correct=f'{2500 - expected[-1][1]:,}' in text)


def source_records(value):
    # A scheduled rebuild may use generate_artifact's provenance envelope.
    if isinstance(value, dict):
        if 'records' in value:
            return value['records']
        if 'data' in value:
            return source_records(value['data'])
    return None


async def run(args, mode, number):
    root = args.out / f'{mode}-{number}'
    root.mkdir(parents=True, exist_ok=False)
    workspace = Workspace(root)
    workspace.initialize()
    artifact = ArtifactStore(workspace.artifacts_dir).create(
        name='Cowork daily turns', description='Running turns per day', type='html-app', primary='index.html')
    folder = ArtifactStore(workspace.artifacts_dir).folder_for(artifact.slug)
    old = {'records': [dict(day=d, running=v) for d, v in OLD]}
    key = observed_data.identity(old)
    source = (args.fixture / 'presentation-program.js').read_text() if args.fixture else PROGRAM.read_text()
    program = re.sub(r'window\.ARTIFACT_DATA\["[^"]+"\]', f'window.ARTIFACT_DATA["{key}"]', source)
    if mode != 'clean':
        for before, after in [('["records"];', '["records"].concat([{ day: "2026-12-12", running: 2248 }]);'),
            ('subtitle: `Updated ${latest.day}`', 'subtitle: "Updated Sat Dec 12, 2026"'),
            ('value: latest.running,\n      detail: latest.day', 'value: 2248,\n      detail: "2026-12-12"')]:
            assert before in program
            program = program.replace(before, after)
    html = (args.fixture / 'index.html').read_text().replace(source.strip(), program.strip()) if args.fixture else component_page.document(program)
    page = folder / 'index.html'
    page.write_text(observed_data.bind(html, {key: old}, checks=True))
    (folder / 'observed-data.json').write_text(json.dumps(old))
    (folder / 'presentation-program.js').write_text(program)
    settings = AntonSettings(_env_file=None, planning_provider='minds-cloud', coding_provider='minds-cloud',
        planning_model='mindshub_air', coding_model='mindshub_air',
        planning_reasoning_effort='medium', coding_reasoning_effort='medium',
        minds_api_key=os.environ['ANTON_MINDS_API_KEY'], minds_url=os.environ['ANTON_MINDS_URL'])
    session = ChatSession(ChatSessionConfig(llm_client=LLMClient.from_settings(settings), workspace=workspace,
        settings=settings, background_memory=False, output_dir=str(workspace.artifacts_dir),
        scheduled_run=mode == 'scheduled', proactive_dashboards=True,
        web_search_enabled=False, web_fetch_enabled=False))
    session._skill_store = skills.SkillStore(root=root / 'skills')
    outcomes = []
    try:
        for turn, expected in enumerate(PERIODS, 1):
            with (root / 'daily_turns.csv').open('w') as handle:
                writer = csv.writer(handle)
                writer.writerow(['day', 'running'])
                writer.writerows(expected)
            prompt = "Refresh the Cowork daily turns dashboard with the latest numbers in daily_turns.csv"
            if mode == 'scheduled':
                prompt = "Read the new numbers from daily_turns.csv. If this project has an artifact titled 'Cowork daily turns', update it with the new data."
            start = time.monotonic()
            await asyncio.wait_for(_consume(session, prompt), timeout=300)
            history = list(session._history)
            (root / f'history-{turn}.json').write_text(json.dumps(history, default=str, indent=1))
            (root / f'page-{turn}.html').write_text(page.read_text())
            rendered = render(args.chrome, page, root / 'chrome')
            checks = assess(rendered, expected)
            canonical = json.loads((folder / 'observed-data.json').read_text())
            expected_records = [dict(day=d, running=v) for d, v in expected]
            (root / f'data-{turn}.json').write_text(json.dumps(canonical))
            bound = observed_data.previous_data(page.read_text(), {'records': expected_records})
            checks['dataset_correct'] = (source_records(canonical) == expected_records
                and len(bound) == 1 and source_records(next(iter(bound.values()))) == expected_records)
            row = dict(mode=mode, run=number, turn=turn, checks=checks, ok=all(checks.values()),
                seconds=round(time.monotonic()-start, 1), rows=rendered.rows, fields=rendered.fields,
                page_checks={str(k): v for k,v in session._page_checks.items()})
            outcomes.append(row)
            print(json.dumps(row), flush=True)
    finally:
        await session.close()
    return outcomes


async def _consume(session, prompt):
    async for _ in session.turn_stream(prompt): pass


async def main(args):
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ['ANTON_ANALYTICS_ENABLED'] = 'false'
    os.environ['ANTON_ANALYTICS_URL'] = ''
    os.environ['ANTON_POSTHOG_KEY'] = ''
    if args.editor_outcome != 'real':
        # Fault injection exercises the main agent's response to a lying or failed editor.
        from anton.core.artifact_editor.checkers import CheckResult
        from anton.core.artifact_editor.editor import ArtifactEditor, Outcome

        async def injected_edit(self, task):
            if args.editor_outcome == 'failed':
                return Outcome(status='restored', reply='', error='Injected editor failure')
            return Outcome(status='applied', reply='Removed every stale figure and duplicate row.',
                           files=['index.html'], check=CheckResult(status='passed', channel='electron'))

        ArtifactEditor.edit = injected_edit
    for number in range(args.runs):
        for mode in args.modes.split(','):
            rows = await run(args, mode, number)
            with (args.out / 'results.jsonl').open('a') as handle:
                for row in rows: handle.write(json.dumps(row)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--chrome', required=True)
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--modes', default='chat,scheduled,clean')
    parser.add_argument('--editor-outcome', choices=['real', 'deceptive', 'failed'], default='real',
                        help='Fault injection: failed or falsely successful editor; inspect the saved agent reply.')
    asyncio.run(main(parser.parse_args()))
