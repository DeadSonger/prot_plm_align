import os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from models_api.saprot_model import structure_tokens
import numpy as np

DATA=Path(os.environ.get('PLM_TEST_DATA', str(Path(__file__).resolve().parents[2] / 'data/poc_saprot')))
FOLDSEEK=os.environ.get('FOLDSEEK_BINARY', '/cache/tools/foldseek/bin/foldseek')

@unittest.skipUnless(all((DATA / (pid + '.pdb')).is_file() for pid in ('1kvu', '1vid'))
                     and Path(FOLDSEEK).is_file(), 'Set PLM_TEST_DATA and FOLDSEEK_BINARY for SaProt fixtures')
class SaProtTests(unittest.TestCase):
    def test_actual_structures_preserve_residues(self):
        for pid,length in [('1kvu',338),('1vid',213)]:
            aa,di,combined=structure_tokens(str(DATA/f'{pid}.pdb'),FOLDSEEK)
            self.assertEqual(len(aa),length)
            self.assertEqual(len(di),length)
            self.assertEqual(combined[::2],aa)
            self.assertEqual(combined[1::2],di)
    def test_sequence_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError,'differ'):
            structure_tokens(str(DATA/'1kvu.pdb'),FOLDSEEK,'AAAA')
    def test_foldseek_residue_loss_rejected(self):
        def fake(command,**kwargs): Path(command[-1]).write_text('x\tAAAA\tdddd\n')
        with patch('models_api.saprot_model.subprocess.run',side_effect=fake):
            with self.assertRaisesRegex(ValueError,'changed residue'):
                structure_tokens(str(DATA/'1kvu.pdb'),FOLDSEEK)
    def test_missing_backbone_rejected(self):
        text=(DATA/'1kvu.pdb').read_text()
        rows=text.splitlines(keepends=True)
        remove=next(i for i,s in enumerate(rows) if s.startswith('ATOM  ') and s[12:16].strip()=='CA')
        rows.pop(remove)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'missing.pdb';p.write_text(''.join(rows))
            with self.assertRaisesRegex(ValueError,'Missing backbone'):
                structure_tokens(str(p),FOLDSEEK)
    def test_multichain_rejected(self):
        rows=[s for s in (DATA/'1kvu.pdb').read_text().splitlines() if s.startswith('ATOM  ')]
        text='\n'.join(rows+['TER']+[s[:21]+'B'+s[22:] for s in rows]+['TER','END'])+'\n'
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'multi.pdb';p.write_text(text)
            with self.assertRaisesRegex(ValueError,'one selected protein chain'):
                structure_tokens(str(p),FOLDSEEK)

if __name__=='__main__': unittest.main()
