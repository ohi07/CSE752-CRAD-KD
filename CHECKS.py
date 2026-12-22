import sys, types, subprocess, tempfile, pathlib, json, contextlib, io, runpy
from unittest.mock import patch
from scripts.export_logs import export
import pandas as pd

def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        d = root/"outputs/checkpoints/students/sample"
        d.mkdir(parents=True)
        (d/"summary.json").write_text('{"seed":42,"config":{"path":"PRIVATE"},"method":"smoke","test_best":{"top1_acc":80}}')
        export(root)
        data = json.loads(next((root/"logs").rglob("summary.json")).read_text())
        assert data == dict(seed=42, method="smoke", test_best=dict(top1_acc=80))
    print("Synthetic log redaction passed")
    u = types.ModuleType("src.utils")
    u.load_config=lambda _:dict(seeds_3=[42,123,456])
    with patch.dict(sys.modules, {"src.utils":u}):
        for script,count in [("run_main_benchmark",96),("run_ablations",54)]:
            out = io.StringIO()
            with patch.object(sys,"argv",[script,"--dry-run","--base-config","custom.yaml"]),contextlib.redirect_stdout(out):
                runpy.run_path("scripts/"+script+".py",run_name="__main__")
            assert out.getvalue().count("--base-config custom.yaml")==count
            print(script, count,"commands passed with stub config")
        paired = runpy.run_path("scripts/aggregate_results.py")["compute_paired_tests"]
        rows=[]
        for method, values in [("dkd",[1,None,3,4]),("crad_kd",[2,3,None,7])]:
            for seed,value in enumerate(values):
                rows.append(dict(dataset="cifar100",ir=1,teacher_quality="strong",teacher_arch="resnet34",
                                 student_arch="mobilenetv2",teacher_seed=42,seed=seed,method=method,
                                 top1_acc=value,macro_f1=value,worst_class_acc=value,ece_pct=value))
        result=paired(pd.DataFrame(rows))
        assert len(result)==4 and (result.n_seeds==2).all() and (result.delta==2).all()
        print("Synthetic missing-seed pairing passed")

if __name__=="__main__":
    main()
