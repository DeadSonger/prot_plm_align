import unittest
from unittest.mock import patch
import torch
from algo.cosine import CosineComputer
from algo.multiple_alignment import multiple_alignment
from protein_repr.protein_representation import ProteinRepresentation


class CosineTests(unittest.TestCase):
    def test_reference_and_zero(self):
        a = torch.tensor([[3., 4.], [0., 0.]], requires_grad=True)
        b = torch.tensor([[0., 2.], [1., 0.]])
        got = CosineComputer('cpu')(a, b)
        torch.testing.assert_close(got, torch.tensor([[.8, .6], [0., 0.]]))
        self.assertEqual(got.device.type, 'cpu')
        self.assertFalse(got.requires_grad)
        self.assertEqual(a[0, 0].item(), 3.)

    def test_no_cuda(self):
        with patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(CosineComputer().device.type, 'cpu')
            with self.assertRaises(RuntimeError):
                CosineComputer('cuda')

    def test_oom_fallback(self):
        with patch('torch.cuda.is_available', return_value=True):
            c = CosineComputer()
        original = c._compute
        def compute(a, b, device):
            if device.type == 'cuda':
                raise torch.cuda.OutOfMemoryError('test')
            return original(a, b, device)
        with patch.object(c, '_compute', side_effect=compute):
            torch.testing.assert_close(c(torch.eye(2), torch.eye(2)), torch.eye(2))
        self.assertEqual(c.device.type, 'cpu')
        self.assertEqual(c.used_devices, {'cpu'})
        with patch('torch.cuda.is_available', return_value=True):
            c = CosineComputer('cuda')
        with patch.object(c, '_compute', side_effect=torch.cuda.OutOfMemoryError):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                c(torch.eye(2), torch.eye(2))

    def test_alignment(self):
        prots = [ProteinRepresentation(str(i), ['A', 'B'], [('A', 1, ''), ('A', 2, '')],
                  torch.eye(2).roll(i, dims=0)) for i in range(3)]
        cpu = multiple_alignment(prots, device='cpu')
        auto = multiple_alignment(prots)
        self.assertEqual(cpu.align, auto.align)
        if torch.cuda.is_available():
            self.assertEqual(cpu.align, multiple_alignment(prots, device='cuda').align)

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            CosineComputer('cpu')(torch.zeros(3, 2), torch.zeros(3, 4))


if __name__ == '__main__':
    unittest.main()
