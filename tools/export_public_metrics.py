"""Extract public numeric summaries only. No raw samples, paths, IDs or credentials."""
import json
from pathlib import Path
from drive_agent_3d.seg_eval.audit import report,catalog
from drive_agent_3d.seg_eval.sources import DEFAULTS
def extract():
    out={}
    for ds,display in catalog.DISPLAY.items():
        runs={}
        models=list(catalog.registry(ds))
        for m in sorted(models,key=lambda m:m!=DEFAULTS[ds][1]):
            with catalog.opened(ds,m) as (db,meta):
                spec=report.spec_for(ds,m,meta)
                if not report.report_path(spec).exists():print("missing",m);continue
                with report.report(spec) as r:
                    assert r.info['expected']==r.info['coverage']['ok']
                    assert (r.cube[:7].sum(axis=0)==r.matrix).all()
                    assert (r.cube[7:11].sum(axis=0)==r.matrix).all()
                    assert (r.cube[11:15].sum(axis=0)==r.matrix).all()
                    assert m not in runs
                    runs[m]={'points':int(r.matrix.sum()),'h':r.cube[:15].tolist()}
                    print(display,m,r.summary['miou'],r.info['expected'],r.summary['points'])
                    n=r.info['expected']
                    names=r.names
        out[display]=dict(runs=runs,frames=n,classes=names)
    return out
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(extract(),ensure_ascii=False,separators=(',',':')))
