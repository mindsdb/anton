"""The live benchmark must reject a page whose data is newer than its headline."""
from scripts.bench_artifact_refresh import PERIODS, Rendered, assess


def rendered(expected, *, headline=None, date=None, duplicate=False):
    parsed = Rendered()
    rows = expected + expected[-1:] if duplicate else expected
    parsed.feed(
        '<strong class="lead-value">' + (headline or f'{expected[-1][1]:,}') + '</strong>'
        '<p class="subtitle">Updated ' + (date or expected[-1][0]) + '</p>'
        '<p>Target 2,500; remaining ' + str(2500 - expected[-1][1]) + '</p>'
        '<table><tbody>' + ''.join(f'<tr><td>{day}</td><td>{count:,}</td></tr>' for day, count in rows)
        + '</tbody></table>')
    return parsed


def test_rendered_headline_and_date_must_match_even_when_table_has_latest_values():
    checks = assess(rendered(PERIODS[0], headline='2,248', date='Sat Dec 12, 2026'), PERIODS[0])
    assert checks['rows_correct']
    assert not checks['headline_correct']
    assert not checks['date_correct']


def test_duplicate_date_row_fails_even_when_all_headline_values_are_correct():
    checks = assess(rendered(PERIODS[0], duplicate=True), PERIODS[0])
    assert checks['headline_correct'] and checks['date_correct']
    assert not checks['rows_correct']


def test_consecutive_refresh_requires_the_second_period_everywhere():
    assert all(assess(rendered(PERIODS[0]), PERIODS[0]).values())
    assert not all(assess(rendered(PERIODS[0]), PERIODS[1]).values())
    assert all(assess(rendered(PERIODS[1]), PERIODS[1]).values())


def test_rebuild_may_preserve_units_and_wrap_observed_records_with_provenance():
    from scripts.bench_artifact_refresh import source_records
    expected = [{'day': d, 'running': v} for d, v in PERIODS[0]]
    assert source_records({'source': 'daily_turns.csv', 'data': {'records': expected}}) == expected
    page = rendered(PERIODS[0], headline='2,403 turns')
    assert all(assess(page, PERIODS[0]).values())
