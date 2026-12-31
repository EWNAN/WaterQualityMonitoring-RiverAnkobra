"""Run from the project directory with python -m unittest -v."""
import unittest
import numpy as np
import pandas as pd
import forecast as f


class ForecastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = f.SAMPLE.read_bytes()
        cls.df = f.read_data(cls.raw)
        cls.ref = f.saved(cls.raw)

    def test_reference_dates(self):
        self.assertEqual((len(self.df), self.df[f.Y].count()), (122,99))
        self.assertTrue(self.df[f.Y].equals(self.df.SSC))
        self.assertEqual(list(self.df.index[-6:]),list(pd.date_range("2024-09-01",periods=6,freq="MS")))
        self.assertEqual(set(self.ref),set(f.MODELS))

    def test_inputs(self):
        for raw in (b"", b"wrong,header\n1,2", self.df.iloc[[0,0]].to_csv().encode(),
                    self.df.to_csv().replace("2015-01-01","2015-01-02").encode(),
                    self.df.assign(Turbidity_Index="bad").to_csv().encode()):
            with self.assertRaises(ValueError):
                f.read_data(raw)
        clean = self.df.dropna().sort_index(ascending=False)
        parsed = f.read_data(clean.to_csv().encode())
        self.assertTrue(pd.isna(parsed.loc["2024-08-01",f.Y]))
        self.assertTrue(parsed.index.is_monotonic_increasing)
        self.assertFalse(f.saved(clean.to_csv().encode()))

    def test_gaps_and_chronology(self):
        train,labels,test = f.windows(self.df)
        self.assertLess(train.index[-1],test.index[0])
        self.assertTrue(labels.notna().all())
        self.assertEqual(test.iloc[0,0],self.df.loc["2024-07-01",f.Y])
        self.assertEqual(test.iloc[1,0],self.df.iloc[-6][f.Y])
        invalid = self.df.copy()
        invalid.loc[invalid.index[-1],f.Y] = np.nan
        for df in (invalid,self.df.iloc[:30]):
            with self.assertRaises(ValueError):
                f.validate(df)

    def test_no_current_or_future_observation_leakage(self):
        # Changing both index values in the first scored month must not change
        # its own prediction, even via scaling, model selection or feature filling.
        altered = self.df.copy()
        altered.loc[altered.index[-6],[f.Y, f.X]] = [8.,2.]
        for name in f.MODELS:
            with self.subTest(model=name):
                base = f.calculate(self.df,name)["forecast"]
                new = f.calculate(altered,name)["forecast"]
                np.testing.assert_allclose(base, self.ref[name]["forecast"], atol=0.005)
                self.assertAlmostEqual(base[0],new[0],places=5)
                self.assertEqual(len(base),6)
                self.assertTrue(np.isfinite(base).all())

    def test_scores(self):
        np.testing.assert_allclose(f.scores([1,2],[2,5]), [2,np.sqrt(5)])

    def test_app(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(f.ROOT/"app.py"),default_timeout=30).run()
        for name in f.MODELS:
            app.sidebar.selectbox[0].select(name).run()
            self.assertFalse(app.exception)
            expected=f.scores(self.df[f.Y].iloc[-6:],self.ref[name]["forecast"])
            self.assertEqual([m.value for m in app.metric[:2]],[f"{v:.4f}" for v in expected])
        app.radio[0].set_value("Upload CSV").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.info)

if __name__ == "__main__":
    unittest.main()
