"""CLI preflight must preserve reports before starting training or serving."""
import importlib
import sys
from unittest.mock import Mock

import pytest


@pytest.fixture(params=['runner', 'campus_run'])
def cli(request):
    return importlib.import_module(f'fairjob_ranker.simulation.{request.param}')


@pytest.mark.parametrize('report_kind', ['directory', 'file', 'symlink', 'broken_symlink'])
def test_existing_report_is_rejected_before_training(cli, tmp_path, monkeypatch, capsys, report_kind):
    report = tmp_path / 'report'
    sentinel = tmp_path / 'published.json'
    sentinel.write_text('original evidence\n')
    if report_kind == 'directory':
        report.mkdir()
        sentinel = report / 'results.json'
        sentinel.write_text('original evidence\n')
    elif report_kind == 'file':
        report.write_text('original evidence\n')
        sentinel = report
    elif report_kind == 'symlink':
        report.symlink_to(sentinel)
    else:
        report.symlink_to(tmp_path / 'missing-report')
    out = tmp_path / 'new-run'
    prepare = Mock(side_effect=AssertionError('training must not start'))
    server = Mock(side_effect=AssertionError('serving must not start'))
    monkeypatch.setattr(cli, 'prepare', prepare)
    monkeypatch.setattr(cli, 'server', server)
    monkeypatch.setattr(sys, 'argv', ['simulation', '--out', str(out), '--report', str(report)])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert '--report' in capsys.readouterr().err
    prepare.assert_not_called()
    server.assert_not_called()
    assert not out.exists()
    assert sentinel.read_text() == 'original evidence\n'
    if report_kind in ('symlink', 'broken_symlink'):
        assert report.is_symlink()


def test_existing_default_report_is_also_protected(cli, tmp_path, monkeypatch):
    name = 'synthetic-ab-v1' if cli.__name__.endswith('.runner') else 'campus-coupons-v1'
    report = tmp_path / 'reports' / name
    report.mkdir(parents=True)
    sentinel = report / 'results.json'
    sentinel.write_text('published results\n')
    prepare = Mock(side_effect=AssertionError('training must not start'))
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    monkeypatch.setattr(cli, 'prepare', prepare)
    monkeypatch.setattr(sys, 'argv', ['simulation'])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    prepare.assert_not_called()
    assert not (tmp_path / 'runs').exists()
    assert sentinel.read_text() == 'published results\n'


def test_fresh_report_path_reaches_preparation(cli, tmp_path, monkeypatch):
    class PreparationReached(Exception):
        pass

    config = tmp_path / 'config.json'
    out = tmp_path / 'new-run'
    report = tmp_path / 'new-parent' / 'report'
    prepare = Mock(side_effect=PreparationReached)
    monkeypatch.setattr(cli, 'prepare', prepare)
    monkeypatch.setattr(sys, 'argv', [
        'simulation', '--config', str(config), '--out', str(out), '--report', str(report),
    ])

    with pytest.raises(PreparationReached):
        cli.main()

    prepare.assert_called_once_with(config, out)
    assert not out.exists()
    assert not report.exists()
