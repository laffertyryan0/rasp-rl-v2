import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent


class PolicyTests(unittest.TestCase):
    def test_low_risk(self):
        self.assertEqual(agent.classify([('M','src/model.py'),('A','tests/test_new.py'),('M','project/STATE.md')]), [])

    def test_control_plane_review(self):
        paths = ['.github/workflows/develop.yml','automation/agent.py','AGENTS.md','project/ROADMAP.md','requirements.txt','project/check.sh','tests/test_old.py']
        self.assertEqual(len(agent.classify([('M', p) for p in paths])), len(paths))
        self.assertTrue(agent.classify([('D','src/model.py')]))

    def test_commands(self):
        self.assertEqual(agent.command('@agent ask why?'), ('ask', 'ask why?'))
        self.assertEqual(agent.command('@agent improve this')[0], 'revise')
        self.assertIsNone(agent.command('not a command'))
        self.assertIsNone(agent.command('@agent '))

    def test_owner_only(self):
        event = {'action':'created','issue':{'pull_request':{}},'repository':{'owner':{'id':1}},'comment':{'user':{'type':'User','id':1},'body':'@agent test'}}
        event['issue']['pull_request'] = {'url':'x'}
        self.assertEqual(agent.owner_command(event)[0], 'test')
        event['comment']['user']['id'] = 2
        self.assertIsNone(agent.owner_command(event))
        event['comment']['user'] = {'type':'Bot','id':1}
        self.assertIsNone(agent.owner_command(event))

    def test_same_repo_only(self):
        pr = {'state':'open','head':{'ref':'agent/1-2','sha':'a'*40,'repo':{'full_name':'x/y'}},'base':{'ref':'main','repo':{'full_name':'x/y'}}}
        self.assertTrue(agent.eligible(pr,'x/y','main'))
        pr['head']['repo']['full_name'] = 'fork/y'
        self.assertFalse(agent.eligible(pr,'x/y','main'))

    def test_provider(self):
        c = agent.config('https://openrouter.ai/api/v1','amazon/ergo-1.0',131072,16384)
        self.assertEqual(c['providers']['development']['models']['coder']['modelID'],'amazon/ergo-1.0')
        self.assertEqual(c['providers']['development']['settings']['apiKey'],'{env:OPENAI_API_KEY}')
        with self.assertRaises(ValueError): agent.config('http://example.com','foo',100,10)
        with self.assertRaises(ValueError): agent.config('https://example.com','foo',100,100)

    def test_development_shell_reuses_provider_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt = Path(tmp) / 'prompt.txt'
            prompt.write_text('prompt')
            env = {
                'PATH': os.environ.get('PATH', ''),
                'HOME': os.environ.get('HOME', ''),
                'OPENAI_API_KEY': 'secret-key',
                'OPENAI_MODEL': 'vendor/model',
                'OPENAI_BASE_URL': 'https://provider.example/v1',
            }
            captured = {}
            class Result:
                returncode = 0
            def fake_run(cmd, env=None, check=False):
                captured['cmd'] = cmd
                captured['env'] = env
                return Result()
            with patch.dict(os.environ, env, clear=True), \
                    patch.object(agent.sp, 'run', side_effect=fake_run):
                self.assertEqual(agent.run_agent(tmp, '/bin/true', prompt), 0)
            cmd = captured['cmd']
            self.assertIn('OPENAI_API_KEY', cmd)
            self.assertIn('OPENAI_MODEL=vendor/model', cmd)
            self.assertIn('OPENAI_BASE_URL=https://provider.example/v1', cmd)
            self.assertNotIn('secret-key', ' '.join(cmd))
            self.assertEqual(captured['env']['OPENAI_API_KEY'], 'secret-key')

    def test_development_shell_uses_openai_base_url_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt = Path(tmp) / 'prompt.txt'
            prompt.write_text('prompt')
            env = {
                'PATH': os.environ.get('PATH', ''),
                'HOME': os.environ.get('HOME', ''),
                'OPENAI_API_KEY': 'secret-key',
                'OPENAI_MODEL': 'vendor/model',
            }
            captured = {}
            class Result:
                returncode = 0
            def fake_run(cmd, env=None, check=False):
                captured['cmd'] = cmd
                return Result()
            with patch.dict(os.environ, env, clear=True), \
                    patch.object(agent.sp, 'run', side_effect=fake_run):
                self.assertEqual(agent.run_agent(tmp, '/bin/true', prompt), 0)
            self.assertIn('OPENAI_BASE_URL=https://api.openai.com/v1', captured['cmd'])


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = self.root/'base'; self.base.mkdir()
        (self.base/'src').mkdir(); (self.base/'src/a.py').write_text('x=1\n')
        (self.base/'old.txt').write_text('old\n')
        (self.base/'AGENTS.md').write_text('old\n')
        (self.base/'.gitignore').write_text('.venv/\n.agent-pr-summary.json\n')
        agent.git(self.base,'init','-q'); agent.git(self.base,'add','.')
        agent.git(self.base,'-c','user.name=t','-c','user.email=t@example.invalid','commit','-qm','base')
        self.work = self.root/'work'; shutil.copytree(self.base,self.work,ignore=shutil.ignore_patterns('.git'))
        self.patch = self.root/'patch'

    def test_roundtrip_real_control_plane_changes_binary_and_deletion(self):
        (self.work/'src/a.py').write_text('x=2\n'); (self.work/'src/new.py').write_text('y=3\n')
        (self.work/'old.txt').unlink(); (self.work/'AGENTS.md').write_text('new instructions\n')
        (self.work/'asset.bin').write_bytes(bytes(range(256)))
        (self.work/'.venv').mkdir(); (self.work/'.venv/ignored').write_text('ignored')
        (self.work/agent.NOTE).write_text('{}')
        agent.snapshot(self.base,self.work,self.patch); agent.apply(self.base,self.patch)
        self.assertEqual((self.base/'AGENTS.md').read_text(),'new instructions\n')
        self.assertEqual((self.base/'asset.bin').read_bytes(),bytes(range(256)))
        self.assertFalse((self.base/'old.txt').exists()); self.assertFalse((self.base/'.venv').exists())
        self.assertFalse((self.base/agent.NOTE).exists())
        self.assertTrue(agent.classify(agent.changed_paths(self.base)))

    def test_symlink_rejected(self):
        (self.work/'src/link.py').symlink_to('/etc/passwd')
        with self.assertRaises(ValueError): agent.snapshot(self.base,self.work,self.patch)

    def test_no_changes(self):
        agent.snapshot(self.base,self.work,self.patch)
        self.assertEqual(self.patch.read_bytes(),b'')

    def test_notes(self):
        (self.work/agent.NOTE).write_text(json.dumps({'summary':'done','tests':'ran','secret':'not included'}))
        self.assertEqual(agent.notes(self.work),{'summary':'done','tests':'ran'})
        (self.work/agent.NOTE).write_text('bad json')
        self.assertEqual(agent.notes(self.work),{})

    def test_read_only_discards_edits(self):
        self.work.rename(self.root/'prior-work')
        artifact = self.root/'proposal'
        def fake_run(work, binary, prompt):
            (work/'src/a.py').write_text('x=9\n'); (work/agent.NOTE).write_text('{"summary":"answer"}')
            return 0
        with patch.object(agent,'run_agent',side_effect=fake_run), patch.dict(os.environ,{'MODE':'ask','GITHUB_OUTPUT':str(self.root/'out')}):
            agent.develop(self.base,'unused','unused',artifact)
        self.assertEqual((artifact/'change.patch').read_bytes(),b'')
        self.assertEqual(json.loads((artifact/'notes.json').read_text()),{'summary':'answer'})

    def test_snapshot_ignores_candidate_git_config(self):
        (self.work/'.git').mkdir(); (self.work/'.git/config').write_text('not valid git config')
        (self.work/'src/a.py').write_text('x=2\n')
        agent.snapshot(self.base,self.work,self.patch)
        self.assertIn(b'+x=2', self.patch.read_bytes())


class PublishTests(unittest.TestCase):
    setUp = PatchTests.setUp
    def setup_publication(self, sensitive=False):
        remote=self.root/'remote.git'
        subprocess.run(['git','init','--bare','-q',str(remote)],check=True)
        agent.git(self.base,'remote','add','origin',str(remote))
        agent.git(self.base,'push','origin','HEAD:refs/heads/main')
        head=agent.git(self.base,'rev-parse','HEAD').decode().strip()
        (self.work/'src/a.py').write_text('x=2\n')
        if sensitive: (self.work/'AGENTS.md').write_text('review this\n')
        artifact=self.root/'proposal'; artifact.mkdir()
        agent.snapshot(self.base,self.work,artifact/'change.patch')
        (artifact/'notes.json').write_text('{"summary":"working change"}')
        env={'GITHUB_REPOSITORY':'x/y','MODE':'develop','NUMBER':'0','BASE':'main','HEAD_SHA':head,'BASE_SHA':head,'BRANCH':'',
             'PROPOSE_RESULT':'success','VERIFY_RESULT':'success','AGENT_OK':'true','GITHUB_RUN_ID':'12','GITHUB_RUN_ATTEMPT':'1',
             'GITHUB_SERVER_URL':'https://github.com','AUTO_MERGE':'true'}
        return artifact, env

    def test_low_risk_publishes_and_requests_exact_head_merge(self):
        artifact, env=self.setup_publication()
        with patch.dict(os.environ,env), patch.object(agent,'gh',side_effect=['https://github.com/x/y/pull/1','merged']) as g:
            agent.publish(self.base,artifact)
        self.assertEqual(g.call_count,2)
        self.assertEqual(g.call_args.args[:2],('pr','merge'))
        self.assertIn('--match-head-commit',g.call_args.args)
        self.assertEqual(g.call_args.args[-1],agent.git(self.base,'rev-parse','HEAD').decode().strip())

    def test_sensitive_real_changes_publish_without_merge(self):
        artifact, env=self.setup_publication(sensitive=True)
        with patch.dict(os.environ,env), patch.object(agent,'gh',return_value='https://github.com/x/y/pull/1') as g:
            agent.publish(self.base,artifact)
        self.assertEqual(g.call_count,1)
        self.assertEqual((self.base/'AGENTS.md').read_text(),'review this\n')

    def test_failed_verification_never_publishes(self):
        artifact, env=self.setup_publication(); env['VERIFY_RESULT']='failure'
        with patch.dict(os.environ,env), patch.object(agent,'gh') as g:
            agent.publish(self.base,artifact)
        g.assert_not_called()
        self.assertEqual((self.base/'src/a.py').read_text(),'x=1\n')


if __name__=='__main__': unittest.main()
