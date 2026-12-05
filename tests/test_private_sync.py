"""Publishing is private-only, checks the base commit, and never pushes main."""
from importlib import import_module
import io
import json
from pathlib import Path
import shutil

import pytest

from tests.test_runtime_transfer import make_source

sync = import_module('src.10_workflows.private_sync')
get_paths = import_module('src.00_common.config').get_paths


def test_public_repository_is_rejected_before_any_data_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, '_git', lambda *a, **k: 'password=fixture-token')
    monkeypatch.setattr(sync.urllib.request, 'urlopen', lambda *a, **k:
                        io.StringIO(json.dumps({'private': False})))
    with pytest.raises(ValueError, match='非公開'):
        sync.repository_info('example/public', root=tmp_path)


def test_changed_remote_base_rejects_save_before_preparing_data(tmp_path, monkeypatch):
    paths = get_paths(tmp_path)
    monkeypatch.setattr(sync, 'repository_info', lambda *a, **k: {'commit': 'b' * 40})
    monkeypatch.setattr(sync, '_git', lambda *a, **k: pytest.fail('No Git write should occur'))
    with pytest.raises(ValueError, match='更新'):
        sync.save_snapshot('example/private', 'a' * 40, paths=paths)


def test_save_only_pushes_new_candidate_branch_without_mutating_source(tmp_path, monkeypatch):
    root = make_source(tmp_path / 'app', b'current DB')
    paths = get_paths(root)
    before = sync.runtime_transfer.hashes(root)
    monkeypatch.setattr(sync, 'repository_info', lambda *a, **k: {'commit': 'a' * 40})
    modeling = import_module('src.40_ai_modeling.prediction_bundle')
    def export_bundle(output, **kwargs):
        shutil.copytree(root / 'prediction_bundle', output)
        return {'model_id': 'test-model'}

    monkeypatch.setattr(modeling, 'export_bundle', export_bundle)
    commands = []

    def git(args, **kwargs):
        commands.append(args)
        if args[:2] == ['config', 'user.name']:
            return 'Test'
        if args[:2] == ['config', 'user.email']:
            return 'test@example.invalid'
        if args[:2] == ['rev-parse', 'HEAD']:
            return 'c' * 40
        return ''

    monkeypatch.setattr(sync, '_git', git)
    rename = Path.rename

    def reject_restore_rename(path, destination):
        if path.name == 'restored':
            raise PermissionError('WinError 5: restore directory move denied')
        return rename(path, destination)

    verified = []

    def verify(path):
        assert not commands
        assert (path / 'data/racing.duckdb').read_bytes() == b'current DB'
        verified.append(path)

    monkeypatch.setattr(Path, 'rename', reject_restore_rename)
    verifier = import_module('scripts.verify_private_runtime')
    monkeypatch.setattr(verifier, 'main', verify)
    result = sync.save_snapshot('example/private', 'a' * 40, paths=paths, verify=True)
    assert len(verified) == 1 and not verified[0].exists()
    pushes = [args for args in commands if args[0] == 'push']
    assert len(pushes) == 1
    assert pushes[0][2].startswith('HEAD:refs/heads/snapshots/gui-')
    assert result['commit'] == 'c' * 40
    assert sync.runtime_transfer.hashes(root) == before


def test_wrong_downloaded_commit_never_activates(tmp_path, monkeypatch):
    root = make_source(tmp_path / 'app', b'current DB')
    paths = get_paths(root)
    before = sync.runtime_transfer.hashes(root)
    monkeypatch.setattr(sync, 'repository_info', lambda *a, **k: {'commit': 'a' * 40})
    monkeypatch.setattr(sync, '_git', lambda args, **kwargs: 'b' * 40 if args[0] == 'rev-parse' else '')
    with pytest.raises(ValueError, match='SHA'):
        sync.restore_snapshot('example/private', 'a' * 40, paths=paths, expected_hashes=before)
    assert sync.runtime_transfer.hashes(root) == before


@pytest.mark.parametrize('save_failure, ref_changed', [(False, False), (True, False), (False, True)])
def test_daily_model_updates_ref_only_after_verified_snapshot(
    tmp_path, monkeypatch, save_failure, ref_changed
):
    paths = get_paths(tmp_path)
    repository = 'example/private'
    current_ref = 'a' * 40
    new_ref = 'b' * 40
    updates = []
    events = []

    def request(path, *, root, value=None):
        nonlocal current_ref
        if path.endswith('/PRIVATE_DATA_REPOSITORY'):
            return {'value': repository}
        assert path.endswith('/PRIVATE_DATA_REF')
        if value is not None:
            assert events == ['verified and pushed']
            updates.append(value)
            current_ref = value
        return {'value': current_ref}

    def save(target, base, *, paths, check_idle, verify):
        nonlocal current_ref
        assert target == repository and base == 'c' * 40 and verify
        if save_failure:
            raise ValueError('Snapshot verification failed')
        events.append('verified and pushed')
        if ref_changed:
            current_ref = 'd' * 40
        return {'commit': new_ref, 'model_id': 'latest'}

    monkeypatch.setattr(sync, '_github_request', request)
    monkeypatch.setattr(sync, 'repository_info', lambda *a, **k: {'commit': 'c' * 40})
    monkeypatch.setattr(sync, 'save_snapshot', save)
    if save_failure:
        with pytest.raises(ValueError, match='verification failed'):
            sync.apply_latest_model_to_daily_prediction(paths=paths)
    elif ref_changed:
        with pytest.raises(RuntimeError, match=new_ref):
            sync.apply_latest_model_to_daily_prediction(paths=paths)
    else:
        result = sync.apply_latest_model_to_daily_prediction(paths=paths)
        assert result == {'commit': new_ref, 'model_id': 'latest', 'previous_ref': 'a' * 40}
    assert updates == ([] if save_failure or ref_changed else [new_ref])
