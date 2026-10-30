"""Run the v4 notebook's cells through a whole campaign on the CPU fixture.

Each loop pass stands for one Colab runtime. Nothing here is a measurement: the closure
must report status=rehearsal, and fixture state refuses to mix with a CUDA campaign.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile


def run_notebook(path,state,runtime,approve=None,overrides=None,stop_after=None):
    os.environ['RSB_RUNTIME_MARKER']=str(state.parent/f'runtime-{runtime}')
    notebook=json.loads(path.read_text());ns={'__name__':'__notebook__'}
    for cell in notebook['cells']:
        if cell['cell_type']!='code': continue
        print('Executing',cell['id'],flush=True)
        exec(compile(''.join(cell['source']),f"{path.name}:{cell['id']}",'exec'),ns)
        if cell['id']=='C01':
            ns.update(PERSISTENCE='directory',STATE_DIRECTORY=str(state),CUDA_MODE='rehearsal',DOWNLOAD_RESULTS=False,APPROVE_FREEZE=approve or '',**(overrides or {}))
        if cell['id']==stop_after: return ns  # The runtime dies here.
    return ns


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--notebook',type=Path,default=Path(__file__).resolve().parents[1]/'notebooks/radar_stream_validation_v4.ipynb')
    p.add_argument('--keep',type=Path);a=p.parse_args()
    root=Path(tempfile.mkdtemp(prefix='rsb-rehearsal-'));state=root/'state'
    run_notebook(a.notebook,state,'a')
    ledger=json.loads((state/'campaign.json').read_text());digest=ledger['freeze']['candidate_sha256']
    assert ledger['stages']['pilot']['status']=='complete'
    def stops(expect,**kw):
        try: run_notebook(a.notebook,state,**kw)
        except Exception as error:
            if type(error).__name__!='StopCampaign' or expect not in str(error): raise
            print('Refused as designed:',error);return
        raise AssertionError('Expected a stop: '+expect)
    stops('APPROVE_FREEZE',runtime='b')
    run_notebook(a.notebook,state,'b',digest)
    stops('already ran another',runtime='b',approve=digest)
    # A runtime dying mid-session loses nothing finished; the next runtime continues it.
    run_notebook(a.notebook,state,'c',digest,stop_after='C20')
    assert (state/'confirm-2'/'suites'/'h1.tar.gz').exists() and not (state/'confirm-2'/'evidence.zip').exists()
    run_notebook(a.notebook,state,'c2',digest)
    assert len(json.loads((state/'campaign.json').read_text())['stages']['confirm-2']['runtimes'])==2
    run_notebook(a.notebook,state,'d',digest)
    closure=json.loads((state/'campaign.json').read_text())['closure']
    assert closure['status']=='rehearsal',closure['status']
    print(json.dumps({k:closure[k] for k in ('status','sessions','verdicts','incomplete_requirements','owner_decisions','figures_missing')},indent=2,ensure_ascii=False))
    if a.keep: shutil.rmtree(a.keep,ignore_errors=True);shutil.copytree(state,a.keep)
    shutil.rmtree(root)


if __name__=='__main__': main()
