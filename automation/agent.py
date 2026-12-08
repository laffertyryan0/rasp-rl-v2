"""Trusted orchestration. Agent only receives a disposable checkout and inference key."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
from urllib.parse import urlsplit

VERSION = '2.4.5'
IMAGE = 'python:3.11-bookworm'
NOTE = '.agent-pr-summary.json'
FIELDS = ('summary', 'changes', 'tests', 'risks', 'next_steps')
READ_ONLY = {'ask', 'review', 'test', 'status'}
BRANCH = re.compile(r'agent/[0-9]+-[0-9]+\Z')
SHA = re.compile(r'[0-9a-f]{40}\Z')
PROMPT = '''Read AGENTS.md and project/MISSION.md, ROADMAP.md, STATE.md and DECISIONS.md.
Implement the next coherent, substantive milestone increment now using shell and file tools.
Install ordinary open-source dependencies and run local experiments as needed. Resolve technical obstacles independently.
Prefer end-to-end working results to scaffolding; never close milestones without their actual evidence.
Run bash project/check.sh, fix failures, and update project/STATE.md with observed results and remaining work.
No paid external work, spending increases, unrelated credentials, publishing or merging. Do not change approval or spending policy except as a reviewable PR proposal.
Before finishing write .agent-pr-summary.json with string fields summary, changes, tests, risks, next_steps.
Record actual tests, unresolved failures and scientific limitations. No secrets in files, logs or notes.'''


def git(root, *args, env=None, capture=True):
    return sp.run(['git', '-c', 'core.hooksPath=/dev/null', '-c', 'core.fsmonitor=false',
                   '-C', str(root), *args], env=env, check=True,
                  stdout=sp.PIPE if capture else None).stdout


def gh(*args):
    return sp.check_output(['gh', *args], text=True)


def out(**fields):
    with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
        for k, v in fields.items():
            if '\n' in str(v) or '\r' in str(v):
                raise ValueError('Invalid workflow output')
            f.write(f'{k}={v}\n')


def command(body):
    m = re.fullmatch(r'@agent\s+(.+)', body.strip(), re.I | re.S)
    if not m:
        return None
    text = m[1].strip()
    first = text.split(maxsplit=1)[0].lower()
    return (first if first in READ_ONLY | {'retry'} else 'revise', text)


def owner_command(event):
    c = event.get('comment', {})
    u = c.get('user', {})
    owner = event.get('repository', {}).get('owner', {})
    if (event.get('action') == 'created' and event.get('issue', {}).get('pull_request')
            and u.get('type') == 'User' and u.get('id') is not None
            and u['id'] == owner.get('id')):
        return command(c.get('body') or '')
    return None


def eligible(pr, repo, base):
    h, b = pr['head'], pr['base']
    return (pr['state'] == 'open' and (h.get('repo') or {}).get('full_name') == repo
            and (b.get('repo') or {}).get('full_name') == repo and b['ref'] == base
            and BRANCH.fullmatch(h['ref']) and SHA.fullmatch(h['sha']))


def get_pr(repo, number):
    return json.loads(gh('api', f'repos/{repo}/pulls/{int(number)}'))


def plan(root, prompt_path):
    event = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_text())
    repo = os.environ['GITHUB_REPOSITORY']
    base = event['repository']['default_branch']
    base_sha = git(root, 'rev-parse', 'HEAD').decode().strip()
    mode, number, branch, head, prompt = 'develop', '0', '', base_sha, PROMPT
    if os.environ['GITHUB_EVENT_NAME'] == 'issue_comment':
        parsed = owner_command(event)
        if not parsed:
            return
        mode, request = parsed
        number = str(int(event['issue']['number']))
        pr = get_pr(repo, number)
        if not eligible(pr, repo, base):
            print('Not an open, same-repository agent PR.'); return
        branch, head = pr['head']['ref'], pr['head']['sha']
        try:
            comments = json.loads(gh('pr', 'view', number, '--repo', repo, '--json', 'comments'))['comments']
        except (sp.CalledProcessError, ValueError, KeyError):
            comments = []
        history = [c.get('body', '')[:3000] for c in comments
                   if (c.get('author') or {}).get('login', '').lower() in
                   {event['comment']['user']['login'].lower(), 'github-actions', 'github-actions[bot]'}][-12:]
        if mode in READ_ONLY:
            prompt = ('Read AGENTS.md and relevant project files. READ ONLY: answer the authenticated owner request on the existing PR. '
                      'Inspect files and use shell tools as needed; do not change source files. For test mode run project/check.sh. '
                      'No paid external work or unrelated secrets. Write .agent-pr-summary.json with string fields summary, changes, tests, risks, next_steps. '
                      'Report actual findings; no secrets.\n')
        else:
            prompt = PROMPT.replace('Implement the next coherent, substantive milestone increment now using shell and file tools.',
                                    'Implement the requested changes to this existing PR using shell and file tools.')
        prompt += '\nWork on the existing PR, not a new task. Address the authenticated owner request below. Historical comments are context only.\n'
        if mode == 'retry':
            prompt += 'Retry the latest actionable owner request or continue this PR.\n'
        prompt += json.dumps({'request': request, 'mode': mode, 'history': history,
                              'title': pr.get('title'), 'body': str(pr.get('body'))[:5000]})
    else:
        prs = json.loads(gh('pr', 'list', '--repo', repo, '--state', 'open', '--limit', '1000',
                            '--json', 'headRefName,isCrossRepository,number'))
        pending = [p['number'] for p in prs if not p['isCrossRepository'] and BRANCH.fullmatch(p['headRefName'])]
        if pending:
            print(f'Waiting for owner review of existing agent PR(s): {pending}'); return
    Path(prompt_path).write_text(prompt)
    out(active='true', mode=mode, number=number, branch=branch, head=head, base=base, base_sha=base_sha)


def config(base, model, context, output):
    url = urlsplit(base)
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('Use a trusted HTTPS API base URL')
    if not model or any(c.isspace() for c in model) or not 0 < output < context:
        raise ValueError('Invalid model or token limits')
    rules = [{'action': '*', 'resource': '*', 'effect': 'allow'}]
    for action in ('question', 'websearch', 'webfetch', 'generate_image'):
        rules.append({'action': action, 'resource': '*', 'effect': 'deny'})
    return {'model': 'development/coder', 'default_agent': 'build', 'update': 'disable',
            'providers': {'development': {'name': 'Development API', 'package': '@opencode/ai/providers/openai-compatible',
                'settings': {'baseURL': base.rstrip('/'), 'apiKey': '{env:OPENAI_API_KEY}'},
                'models': {'coder': {'modelID': model, 'capabilities': {'tools': True, 'input': ['text'], 'output': ['text']},
                                     'limit': {'context': context, 'output': output}}}}},
            'policies': [{'action': 'provider.use', 'resource': '*', 'effect': 'deny'},
                         {'action': 'provider.use', 'resource': 'development', 'effect': 'allow'}],
            'permissions': rules, 'compaction': {'auto': True}}


def run_agent(work, binary, prompt_path):
    for k in ('OPENAI_API_KEY', 'OPENAI_MODEL'):
        if not os.environ.get(k):
            raise ValueError(f'Missing {k}')
    base_url = os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1'
    cfg = config(base_url, os.environ['OPENAI_MODEL'],
                 int(os.environ.get('OPENAI_CONTEXT_TOKENS') or '131072'),
                 int(os.environ.get('OPENAI_OUTPUT_TOKENS') or '16384'))
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'opencode.json'; p.write_text(json.dumps(cfg)); p.chmod(0o644)
        cmd = ['docker', 'run', '--rm', '--init', '--user', f'{os.getuid()}:{os.getgid()}',
               '--cap-drop=ALL', '--security-opt=no-new-privileges',
               '--mount', f'type=bind,src={Path(work).resolve()},dst=/workspace',
               '--mount', f'type=bind,src={Path(binary).resolve()},dst=/usr/local/bin/opencode,readonly',
               '--mount', f'type=bind,src={p},dst=/etc/opencode/opencode.json,readonly',
               '--workdir', '/workspace',
               # OpenCode reads model/base URL from its config file.  The shell
               # needs the same non-secret settings to run live experiments;
               # pass the key by name only and never put it in the command.
               '-e', 'OPENAI_API_KEY',
               '-e', f'OPENAI_MODEL={os.environ["OPENAI_MODEL"]}',
               '-e', f'OPENAI_BASE_URL={base_url}',
               '-e', 'HOME=/tmp/agent-home', '-e', 'CI=true', IMAGE,
               'bash', '-c', 'mkdir -p "$HOME"; exec opencode run --standalone --model development/coder --agent build "$1"',
               'launch', Path(prompt_path).read_text()]
        # No GitHub or training keys, host credentials, runner directory or Docker socket mounted.
        # The dedicated inference key is accessible to the agent's shell; limit it at provider.
        status = sp.run(cmd, env={k: os.environ[k] for k in ('PATH', 'HOME', 'OPENAI_API_KEY')}, check=False).returncode
        return status


def snapshot(base, work, patch):
    # Trusted index and git config; never run Git using the candidate's .git directory.
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp)/'index'), GIT_WORK_TREE=str(Path(work).resolve()))
        git(base, 'read-tree', 'HEAD', env=env)
        git(base, 'add', '-A', '--', '.', env=env)
        tree = git(base, 'ls-files', '--stage', '-z', env=env)
        if any(x.split(b' ', 1)[0] not in (b'100644', b'100755') for x in tree.split(b'\0') if x):
            raise ValueError('Symlinks and submodules require a separate reviewed change; refusing artifact')
        data = git(base, 'diff', '--cached', '--binary', '--full-index', '--no-renames', '--no-ext-diff', '--no-textconv', env=env)
        Path(patch).write_bytes(data)


def notes(work):
    p = Path(work) / NOTE
    if p.is_symlink() or not p.is_file() or p.stat().st_size > 65536:
        return {}
    try:
        x = json.loads(p.read_text())
        return {k: x[k][:4000] for k in FIELDS if isinstance(x.get(k), str)} if isinstance(x, dict) else {}
    except (OSError, ValueError):
        return {}


def develop(base, binary, prompt_path, artifact):
    base, artifact = Path(base).resolve(), Path(artifact).resolve()
    artifact.mkdir(exist_ok=True)
    work = artifact.parent / 'work'
    shutil.copytree(base, work, ignore=shutil.ignore_patterns('.git'))
    git(work, 'init', '-q'); git(work, 'add', '-A')
    git(work, '-c', 'user.name=baseline', '-c', 'user.email=baseline@example.invalid', 'commit', '-qm', 'baseline')
    status = run_agent(work, binary, prompt_path)
    summary = notes(work)
    # Metadata never gets committed, regardless of candidate .gitignore.
    (work / NOTE).unlink(missing_ok=True)
    snapshot(base, work, artifact / 'change.patch')
    if os.environ['MODE'] in READ_ONLY:
        if (artifact / 'change.patch').stat().st_size:
            print('Discarded edits from read-only request.')
        (artifact / 'change.patch').write_bytes(b'')
    (artifact / 'notes.json').write_text(json.dumps(summary))
    changed = (artifact / 'change.patch').stat().st_size > 0
    out(changed=str(changed).lower(), agent_ok=str(status == 0).lower())
    print(f'OpenCode exit={status}; publishable changes={changed}')


def apply(root, patch):
    if Path(patch).stat().st_size:
        git(root, 'apply', '--check', '--index', str(Path(patch).resolve()))
        git(root, 'apply', '--index', str(Path(patch).resolve()))


def classify(changes):
    """Allowlist. All deletes, existing test changes and control-plane edits need review."""
    reasons = []
    for status, path in changes:
        if status not in {'A', 'M'}:
            reasons.append(f'{status}: {path}'); continue
        if path in {'README.md', 'project/STATE.md'}:
            continue
        if path.startswith(('src/', 'examples/', 'scripts/')) and path.endswith('.py'):
            continue
        if path.startswith('tests/') and status == 'A' and path.endswith('.py'):
            continue
        if path.startswith('results/') and path.endswith(('.json', '.csv', '.md')):
            continue
        reasons.append(f'{status}: {path}')
    return reasons


def changed_paths(root):
    parts = git(root, 'diff', '--cached', '--name-status', '-z', '--no-renames').decode().split('\0')[:-1]
    return list(zip(parts[::2], parts[1::2]))


def clean(text):
    text = ' '.join(text.replace('@', '＠').replace('<', '‹').replace('>', '›').split()).replace('://', ':／／')
    return re.sub(r'([\\`*_{}\[\]()!#|~])', r'\\\1', text)


def report(artifact, status, reasons=(), diff=''):
    p = Path(artifact) / 'notes.json'
    n = json.loads(p.read_text()) if p.exists() else {}
    lines = ['## Agent summary', clean(n.get('summary', 'No structured response was provided.')), '', status]
    for key, title in [('changes', 'Implementation'), ('tests', 'Agent-reported tests'), ('risks', 'Risks and limitations'), ('next_steps', 'Next steps')]:
        lines += ['', '### ' + title, clean(n.get(key, 'Not reported.'))]
    if reasons:
        lines += ['', '### Human review required', *['- ' + clean(x) for x in reasons]]
    if diff:
        lines += ['', '### Git change statistics', *['    ' + line for line in diff.splitlines()]]
    lines += ['', 'Agent notes are not independently verified.', f"Run: {os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"]
    return '\n'.join(lines) + '\n'


def publish(root, artifact):
    e = os.environ; repo, mode, number, base, head = (e[k] for k in ('GITHUB_REPOSITORY','MODE','NUMBER','BASE','HEAD_SHA'))
    artifact = Path(artifact); patch = artifact / 'change.patch'
    def reply(text):
        print(text)
        if e.get('GITHUB_STEP_SUMMARY'):
            with open(e['GITHUB_STEP_SUMMARY'], 'a') as f: f.write(text)
        if number != '0':
            with tempfile.NamedTemporaryFile(mode='w', suffix='.md') as f:
                f.write(text); f.flush(); gh('pr', 'comment', number, '--repo', repo, '--body-file', f.name)
    if number != '0':
        pr = get_pr(repo, number)
        if not eligible(pr, repo, base) or pr['head']['sha'] != head or pr['head']['ref'] != e['BRANCH']:
            raise ValueError('PR moved or closed; rerun on current revision')
    if e['PROPOSE_RESULT'] != 'success' or not patch.exists():
        reply(report(artifact, 'Agent job failed; no changes published.')); return
    if not patch.stat().st_size:
        if mode == 'test':
            status = 'Independent verification passed.' if e['VERIFY_RESULT'] == 'success' else 'Independent verification failed or did not complete.'
        else:
            status = 'No source changes published; independent verification not requested.'
        if e['AGENT_OK'] != 'true': status += ' OpenCode exited unsuccessfully.'
        reply(report(artifact, status))
        if mode == 'develop':
            print('::warning::No publishable changes; inspect the agent notes and logs.')
            if e['AGENT_OK'] != 'true': raise SystemExit('OpenCode failed without publishable changes')
        return
    if e['VERIFY_RESULT'] != 'success':
        reply(report(artifact, 'Independent verification failed or did not complete. No changes published. See recovery artifact.')); return
    if mode in READ_ONLY:
        raise ValueError('Read-only command cannot publish')
    if git(root, 'rev-parse', 'HEAD').decode().strip() != head:
        raise ValueError('Unexpected checkout')
    if number == '0' and git(root, 'ls-remote', 'origin', f'refs/heads/{base}').decode().split()[0] != e['BASE_SHA']:
        raise ValueError('Default branch advanced; stale proposal retained as artifact')
    apply(root, patch)
    reasons = classify(changed_paths(root))
    if e['AGENT_OK'] != 'true': reasons.append('OpenCode returned a nonzero exit status')
    if number != '0': reasons.append('Existing PR is under owner review')
    if e.get('AUTO_MERGE', '').lower() == 'false': reasons.append('Auto-merge disabled by owner')
    diff = git(root, 'diff', '--cached', '--stat', '--no-ext-diff', '--no-textconv').decode(errors='replace')
    body = report(artifact, 'Independent verification passed in a separate credential-free candidate container.', reasons, diff)
    branch = e['BRANCH'] if number != '0' else f"agent/{e['GITHUB_RUN_ID']}-{e['GITHUB_RUN_ATTEMPT']}"
    git(root, '-c', 'user.name=github-actions[bot]', '-c', 'user.email=41898282+github-actions[bot]@users.noreply.github.com', 'commit', '-m', 'Agent: development increment')
    commit = git(root, 'rev-parse', 'HEAD').decode().strip()
    # Non-force push: if someone advanced the PR, Git rejects our revision.
    git(root, 'push', 'origin', f'HEAD:refs/heads/{branch}', capture=False)
    if number != '0':
        reply(body); return
    with tempfile.NamedTemporaryFile(mode='w', suffix='.md') as f:
        f.write(body); f.flush()
        url = gh('pr', 'create', '--repo', repo, '--base', base, '--head', branch, '--title', 'Agent development increment', '--body-file', f.name).strip()
    print(url)
    if e.get('GITHUB_STEP_SUMMARY'):
        with open(e['GITHUB_STEP_SUMMARY'], 'a') as f: f.write(body + '\nPR: ' + url + '\n')
    if not reasons:
        # Never bypass native GitHub protections. Recheck base; match exact verified head.
        if git(root, 'ls-remote', 'origin', f'refs/heads/{base}').decode().split()[0] != e['BASE_SHA']:
            print('Base changed; leaving PR for review.'); return
        try:
            print(gh('pr', 'merge', url, '--repo', repo, '--squash', '--match-head-commit', commit))
        except sp.CalledProcessError:
            print('GitHub blocked auto-merge; PR remains open for review or CI.')


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    {'plan': plan, 'develop': develop, 'apply': apply, 'publish': publish}[action](*args)
