import tempfile,subprocess,sys
from pathlib import Path
from selftest_v10 import fixture
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp); fixture(p/'source',True); fixture(p/'target'); ck=p/'pre'; results=p/'results'
 def run(script,*args):subprocess.run([sys.executable,script,*map(str,args)],check=True)
 run('pretrain_ptm_v14.py','--ptm-root',p/'source','--output-dir',ck,'--device','cpu','--arch','moe','--epochs',1,'--dim',8,'--folds',3,'--threads',1,'--validation','--mask-weight',.1,'--reverse-weight',.05,'--contrast-weight',.05)
 common=['--data-dir',p/'target/data','--features-dir',p/'target/features','--device','cpu','--honest','--cross-prior5','--epochs',1,'--dim',8,'--folds',3,'--threads',1,'--batch-size',16,'--ranking','soft','--tau',1]
 run('train_v14.py',*common,'--output-dir',results/'D2','--pretrained-checkpoint',ck/'epoch_001.pt','--confirm-source-authorized','--transfer-experts','all','--epoch-zero','--submit','--refit')
 assert (results/'D2/refit.pt').exists(); assert (results/'D2/gate_predictions.npz').exists(); assert len((results/'D2/submission.csv').read_text().splitlines())==11
 run('train_v14.py',*common,'--output-dir',results/'baseline_popular','--experts','popular','--moe-branches','none')
 run('train_v14.py',*common,'--output-dir',results/'fewshot','--fit-fraction',.5,'--experts','cross','--no-statistics','--no-bge')
 run('train_v14.py',*common,'--output-dir',results/'deepfm','--experts','deepfm','--moe-branches','none')
 run('generate_report_assets.py','--results-dir',results,'--output-dir',p/'assets')
 assert (p/'assets/metrics.csv').exists(); assert (p/'assets/gate_heatmap.png').exists()
print('V14 synthetic tests passed')
