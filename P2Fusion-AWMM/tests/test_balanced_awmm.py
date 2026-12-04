import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from tools.prepare_awmm_balanced import prepare
from tools.run_awmm_balanced import run

ROOT = Path(__file__).resolve().parents[1]


class BalancedAWMMTests(unittest.TestCase):
    def fixture(self, root):
        source = root / 'source'
        source.mkdir()
        for split, counts in [('train', [('Haze',669),('Rain',2556),('Snow',3093)]),
                              ('val', [('Haze',2)]), ('test', [('Haze',2)])]:
            rows = []
            for weather, n in counts:
                for i in range(n):
                    key = '{}-{}-{}'.format(split, weather, i)
                    row = dict(id=key, group=key, clean_ir_sha256=key+'ir', clean_vis_sha256=key+'vi',
                               weather=weather, level=['Light','Medium','Heavy'][i%3])
                    row.update({k:key for k in ('ir','vis','clean_ir','clean_vis')})
                    rows.append(row)
            (source/(split+'.json')).write_text(json.dumps(dict(schema_version=1, split=split, records=rows)))
        return source

    def test_fixed_sampling_configs_and_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.fixture(root)
            ref = ROOT/'configs/awmm_original_y_bs32_300.json'
            report = prepare(source, ref, root/'a')
            prepare(source, ref, root/'b')
            rows = json.loads((root/'a/splits/train.json').read_text())['records']
            other = json.loads((root/'b/splits/train.json').read_text())['records']
            self.assertEqual(rows, other)
            self.assertEqual(len(rows),3000)
            self.assertEqual(len({r['id'] for r in rows}),2669)
            for weather in ('Haze','Rain','Snow'):
                selected = [r for r in rows if r['weather']==weather]
                self.assertEqual(len(selected),1000)
                self.assertEqual(len({r['id'] for r in selected}),669 if weather=='Haze' else 1000)
            self.assertEqual(report['maximum_update_steps'],23500)
            self.assertEqual(report['milestones'],[3760,7520,11280,15040,18800])
            self.assertEqual(report['unreachable_milestones'],[])
            self.assertEqual(report['nominal_decay_epochs'],[40,80,120,160,200])
            for split in ('val','test'):
                self.assertEqual((source/(split+'.json')).read_bytes(),(root/'a/splits'/(split+'.json')).read_bytes())
            a,b=[json.loads((root/'a'/(n+'.json')).read_text()) for n in ('original','adapted')]
            for key in ('dataset','train','network','teachers'):
                self.assertEqual(a[key],b[key])
            self.assertEqual(len(a['loss']['weights']),5)
            self.assertEqual(len(b['loss']['weights']),8)
            self.assertIsNone(a['init_checkpoint']);self.assertIsNone(b['init_checkpoint'])
            with self.assertRaises(FileExistsError):prepare(source,ref,root/'a')
            corrected=prepare(source,ref,root/'c',milestones=[3760,7520,11280,15040,18800])
            self.assertEqual(corrected['unreachable_milestones'],[])

    def test_runner_sequence_completion_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('original','adapted'):
                (root/(name+'.json')).write_text(json.dumps(dict(run_dir=str(root/name),train=dict(epochs=250))))
            calls=[]
            def finish(args,**kwargs):
                c=json.loads(Path(args[args.index('--config')+1]).read_text())
                folder=Path(c['run_dir']);folder.mkdir(exist_ok=True)
                calls.append((folder.name,args))
                if folder.name=='adapted':
                    self.assertTrue((root/'original/last.pt').exists())
                torch.save(dict(epoch=250,batch_in_epoch=0),folder/'last.pt')
            with patch('tools.run_awmm_balanced.subprocess.run',side_effect=finish):
                run(root,'cpu');run(root,'cpu')
            self.assertEqual([c[0] for c in calls],['original','adapted'])
            self.assertTrue(all('--from-scratch' in args for _,args in calls))
            torch.save(dict(epoch=20,batch_in_epoch=1),root/'adapted/last.pt')
            with patch('tools.run_awmm_balanced.subprocess.run',side_effect=finish):run(root,'cpu')
            self.assertIn('--resume',calls[-1][1])


if __name__=='__main__':unittest.main()
