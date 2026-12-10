import unittest
from analysis import generate
class TestData(unittest.TestCase):
    def test_generation(self):
        d=generate()
        self.assertEqual(len(d),5000)
        self.assertFalse(d.isna().any().any())
        self.assertEqual(set(d.churn),{0,1})
        self.assertTrue(d.equals(generate()))
