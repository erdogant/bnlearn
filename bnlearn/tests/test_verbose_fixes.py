"""Tests for the 21 Dec fixes. Run: PYTHONHASHSEED=0 python -P test_verbose_fixes.py  (with the patched bnlearn installed)."""
import contextlib, io, os, subprocess, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import bnlearn as bn


def captured(f):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        r = f()
    return r, out.getvalue(), err.getvalue()


def test_11b_mean_without_evidence():
    rng = np.random.default_rng(0); x = rng.normal(size=500)
    d = pd.DataFrame(dict(x=x, y=2 * x + 3 + rng.normal(size=500)))
    m = bn.parameter_learning.fit(bn.make_DAG([('x', 'y')]), d, methodtype='lg', verbose=0)
    mean = bn.inference.fit(m, variables=['y'], verbose=0).means['y']
    assert abs(mean - d.y.mean()) < 1e-6, mean


def test_11c_predict_mixed_types():
    df = bn.fetch('sprinkler', as_dataframe=True)
    df['year'] = np.random.default_rng(0).choice([2021, 2022], len(df))
    df['label'] = np.random.default_rng(1).choice(['a', 'b'], len(df))
    m = bn.parameter_learning.fit(bn.structure_learning.fit(df, methodtype='hc', scoretype='bic'), df, methodtype='bayes')
    P = bn.predict(m, df.drop(columns='Wet_Grass').head(20), variables=['Wet_Grass'])
    assert P.notna().all().all() and len(P) == 20


def test_11d_14e_verbose():
    m = bn.fetch('sprinkler')
    _, o, e = captured(lambda: bn.inference.fit(m, variables=['Rain'], evidence={'Wet_Grass': 1}, verbose=0))
    assert o == '' and e == ''
    _, o, e = captured(lambda: bn.sampling(m, n=100, seed=0, verbose=0))
    assert o == '' and e == ''
    _, o, e = captured(lambda: bn.sampling(m, n=100, seed=0, methodtype='gibbs', verbose=0))
    assert o == '' and e == ''
    _, o, e = captured(lambda: bn.inference.fit(m, variables=['Rain'], evidence={'Wet_Grass': 1}, verbose=3))
    assert 'Rain' in o


def test_7b_cg_quiet_and_ml():
    rng = np.random.default_rng(0); n = 600
    a = rng.choice(['x', 'y'], n, p=[.3, .7]); c = rng.choice(['u', 'v'], n)
    d = pd.DataFrame(dict(a=a, b=rng.normal(size=n) + (a == 'x'), c=c))
    G = bn.make_DAG([('a', 'b'), ('c', 'b')])
    r, o, e = captured(lambda: bn.parameter_learning.fit(G, d, methodtype='cg', verbose=0))
    assert o == ''
    p_bayes = bn.parameter_learning.fit(G, d, methodtype='cg', discrete_method='bayes', verbose=0)['model'].get_cpds('a').values
    p_ml = bn.parameter_learning.fit(G, d, methodtype='cg', discrete_method='ml', verbose=0)['model'].get_cpds('a').values
    assert abs(p_ml[0] - (a == 'x').mean()) < 1e-9 and abs(p_bayes[0] - p_ml[0]) > 1e-4


def test_14d_not_in_place():
    df = bn.fetch('sprinkler', as_dataframe=True)
    m0 = bn.fetch('sprinkler'); before = m0['model'].get_cpds('Rain').values.copy()
    m1 = bn.parameter_learning.fit(m0, df, methodtype='ml', verbose=0)
    assert np.allclose(before, m0['model'].get_cpds('Rain').values) and not np.allclose(before, m1['model'].get_cpds('Rain').values)
    bn.parameter_learning.fit(m0, df, methodtype='ml', verbose=0, inplace=True)
    assert not np.allclose(before, m0['model'].get_cpds('Rain').values)


def test_L4_mle():
    df = bn.fetch('sprinkler', as_dataframe=True)
    g = bn.fetch('sprinkler', with_cpt=False)
    assert bn.parameter_learning.fit(g, df, methodtype='mle', verbose=0)['model'] is not None
    try:
        bn.parameter_learning.fit(g, df, methodtype='nonsense', verbose=0); assert False
    except ValueError:
        pass


def test_13a_mermaid_direction():
    m = bn.fetch('sprinkler')
    for d in ['TB', 'LR', 'RL', 'BT']:
        code = bn.plot(m, output='mermaid', params_mermaid={'direction': d})['mermaid']
        assert code.splitlines()[0].strip() == 'flowchart ' + d


def test_13b_no_external_script(tmp='/tmp/bn_plot_test.html'):
    m = bn.fetch('sprinkler')
    for t in ['flowgraph', 'd3graph']:
        bn.plot(m, output='interactive', params_interactive={'type': t, 'filepath': tmp, 'showfig': False})
        assert 'ethicalads' not in open(tmp).read()


def test_L2_hillclimb_deterministic():
    code = ("import warnings,sys;warnings.filterwarnings('ignore');import bnlearn as bn;bn.set_logger(0);"
            "m=bn.fetch('sprinkler');df=bn.sampling(m,n=1000,seed=0);g=bn.structure_learning.fit(df,methodtype='hc',scoretype='bic');"
            "print(sorted(g['model_edges']))")
    outs = {subprocess.run([sys.executable, '-c', code], env={**os.environ, 'PYTHONHASHSEED': str(s)}, capture_output=True, text=True).stdout.strip().splitlines()[-1] for s in range(8)}
    assert len(outs) == 1, outs


if __name__ == '__main__':
    bn.set_logger(0)
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
