"""GUI/CLI private snapshot sync and explicit daily prediction activation."""
from dataclasses import replace
from datetime import datetime, timezone
from importlib import import_module
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import uuid

from scripts import private_snapshot, runtime_transfer

runtime_lock = import_module('src.00_common.runtime_lock').runtime_lock
DAILY_PREDICTION_REPOSITORY = 'teru-hamada/horse_racing_ai'


def _git(args, *, cwd, input=None):
    result = subprocess.run(['git', *args], cwd=cwd, input=input,
        env={**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GCM_INTERACTIVE': 'Never'},
        text=True, encoding='utf-8', errors='replace', capture_output=True, timeout=300)
    if result.returncode:
        raise RuntimeError('Git処理に失敗しました。GitHubへの認証と接続を確認してください。')
    return result.stdout.strip()


def _github_request(path, *, root, value=None):
    credential = _git(['credential', 'fill'], cwd=root, input='protocol=https\nhost=github.com\n\n')
    fields = dict(line.split('=', 1) for line in credential.splitlines() if '=' in line)
    if not fields.get('password'):
        raise RuntimeError('GitHubの認証情報がありません。Git Credential Manager等で認証してください。')

    request = urllib.request.Request(
        'https://api.github.com/' + path,
        data=json.dumps({'value': value}).encode('utf-8') if value is not None else None,
        method='PATCH' if value is not None else 'GET',
        headers={
            'Authorization': 'Bearer ' + fields['password'], 'Accept': 'application/vnd.github+json',
            'Content-Type': 'application/json', 'User-Agent': 'horse-racing-private-sync',
            'X-GitHub-Api-Version': '2022-11-28',
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            if value is None:
                return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'GitHub APIの操作に失敗しました（HTTP {exc.code}）。認証と権限を確認してください。') from None


def repository_info(repository, *, root):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository):
        raise ValueError('リポジトリは owner/name で指定してください。')
    repo = _github_request(f'repos/{repository}', root=root)
    if repo['private'] is not True:
        raise ValueError('非公開リポジトリだけを利用できます。')
    commit = _github_request(f'repos/{repository}/commits/{repo["default_branch"]}', root=root)['sha']
    return {'repository': repository, 'branch': repo['default_branch'], 'commit': commit}


def save_snapshot(repository, expected_base, *, paths, check_idle=lambda: None, verify=False):
    root = paths.root
    if not re.fullmatch(r'[0-9a-fA-F]{40}', expected_base):
        raise ValueError('先に接続確認を実行してください。')
    with runtime_lock(root):
        check_idle()
        info = repository_info(repository, root=root)
        if info['commit'] != expected_base:
            raise ValueError('保存先が更新されています。接続確認をやり直してください。')
        private = root / '.private-runtime'
        private.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=private, prefix='save-') as temporary:
            temporary = Path(temporary)
            candidate = temporary / 'candidate'
            (candidate / 'data').mkdir(parents=True)
            source_hashes = runtime_transfer.hashes(root)
            for name, source in (('racing.duckdb', paths.database), ('features.duckdb', paths.feature_database)):
                if Path(str(source) + '.wal').exists():
                    raise ValueError('DB更新処理を終了してから保存してください。')
                shutil.copy2(source, candidate / 'data' / name)
            modeling = import_module('src.40_ai_modeling.prediction_bundle')
            bundle = modeling.export_bundle(candidate / 'prediction_bundle', paths=replace(
                paths, database=candidate / 'data/racing.duckdb', feature_database=candidate / 'data/features.duckdb'))
            if runtime_transfer.hashes(root) != source_hashes:
                raise ValueError('保存中にローカルデータが更新されました。再実行してください。')
            repository_path = temporary / 'repository'
            manifest = private_snapshot.prepare(candidate, repository_path)
            if verify:
                from scripts import verify_private_runtime

                verified = temporary / 'verified'
                runtime_transfer.materialize(repository_path, verified)
                verify_private_runtime.main(verified)
            branch = 'snapshots/gui-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
            _git(['init', '-b', branch], cwd=repository_path)
            for key in ('user.name', 'user.email'):
                _git(['config', key, _git(['config', key], cwd=root)], cwd=repository_path)
            (repository_path / 'README.md').write_text(
                '# Private runtime candidate\n\nCreated by GUI. Base commit: ' + expected_base +
                '\nAdoption by the prediction workflow is a separate operation.\n', encoding='utf-8')
            _git(['add', '--', 'snapshot.json', 'parts', 'prediction_bundle', '.gitattributes', 'README.md'], cwd=repository_path)
            _git(['commit', '-m', 'Save split private runtime candidate'], cwd=repository_path)
            if repository_info(repository, root=root)['commit'] != expected_base:
                raise ValueError('保存先が更新されています。接続確認をやり直してください。')
            _git(['remote', 'add', 'origin', f'https://github.com/{repository}.git'], cwd=repository_path)
            _git(['push', 'origin', f'HEAD:refs/heads/{branch}'], cwd=repository_path)
            commit = _git(['rev-parse', 'HEAD'], cwd=repository_path)
            return {'commit': commit, 'branch': branch, 'parts': len(manifest['parts']),
                    'bytes': manifest['archive_bytes'], 'url': f'https://github.com/{repository}/tree/{branch}',
                    'model_id': bundle['model_id'] if verify else None}


def apply_latest_model_to_daily_prediction(*, paths, check_idle=lambda: None):
    root = paths.root
    variables = f'repos/{DAILY_PREDICTION_REPOSITORY}/actions/variables'
    ref_path = f'{variables}/PRIVATE_DATA_REF'
    repository_path = f'{variables}/PRIVATE_DATA_REPOSITORY'
    check_idle()
    repository = _github_request(repository_path, root=root)['value']
    previous_ref = _github_request(ref_path, root=root)['value']
    info = repository_info(repository, root=root)
    saved = save_snapshot(repository, info['commit'], paths=paths, check_idle=check_idle, verify=True)
    try:
        if (_github_request(repository_path, root=root)['value'] != repository
                or _github_request(ref_path, root=root)['value'] != previous_ref):
            raise RuntimeError('保存中に日次予想の参照設定が変更されました。')
        _github_request(ref_path, root=root, value=saved['commit'])
        if _github_request(ref_path, root=root)['value'] != saved['commit']:
            raise RuntimeError('更新後の参照SHAが一致しません。')
    except (RuntimeError, OSError) as exc:
        raise RuntimeError(
            f"非公開リポジトリに保存しましたが、日次予想への適用を確認できません。"
            f"保存SHA: {saved['commit']}。{exc}"
        ) from exc
    return {**saved, 'previous_ref': previous_ref}


def restore_snapshot(repository, commit, *, paths, expected_hashes, check_idle=lambda: None):
    if not re.fullmatch(r'[0-9a-fA-F]{40}', commit):
        raise ValueError('取得するコミットSHAを40文字で指定してください。')
    with runtime_lock(paths.root):
        check_idle()
        repository_info(repository, root=paths.root)
        private = paths.root / '.private-runtime'
        private.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=private, prefix='download-') as temporary:
            download = Path(temporary)
            _git(['init'], cwd=download)
            _git(['remote', 'add', 'origin', f'https://github.com/{repository}.git'], cwd=download)
            _git(['fetch', '--depth', '1', 'origin', commit], cwd=download)
            _git(['checkout', '--detach', 'FETCH_HEAD'], cwd=download)
            if _git(['rev-parse', 'HEAD'], cwd=download).lower() != commit.lower():
                raise ValueError('取得したコミットSHAが一致しません。')
            result = runtime_transfer.activate(download, paths.root, expected_hashes=expected_hashes)
            result['commit'] = commit
            return result
