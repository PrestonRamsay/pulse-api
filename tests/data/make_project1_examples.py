# Run from the Project 1 repo root with its venv (needs its data splits):
#   venvScriptspython <this file> <out.json>
# Build a golden example from Project 1 code: real val rows + the Project 1 prediction.
import json, sys, torch, numpy as np, yaml
sys.path.insert(0, '.')
from src.latenet_model import load_latenet
from src.latenet_data import load_eval_split, encode, numeric_inputs, CATEGORICAL
model, saved = load_latenet('models/latenet.pt')
df = load_eval_split(saved['config'], 'val')
last = df[df['service_date'] == df['service_date'].max()]
rows = last.sample(5, random_state=0)
hist = list(saved['scaling']['history'])
idx = encode(rows, saved['vocab'])
cat = torch.from_numpy(np.column_stack([idx[c] for c in CATEGORICAL]))
num = torch.from_numpy(numeric_inputs(rows, saved['scaling']))
with torch.no_grad():
    p = torch.sigmoid(model(cat, num)).numpy()
out = []
for (_, r), prob in zip(rows.iterrows(), p):
    req = {c: str(r[c]) for c in ['route_id','stop_id','point_type','direction_id','standard_type']}
    req['hour'] = int(r['hour']); req['day_of_week'] = int(r['day_of_week'])
    req['time_point_order'] = None if r['time_point_order'] != r['time_point_order'] else float(r['time_point_order'])
    for h in hist: req[h] = float(r[h])
    out.append({'request': req, 'service_date': str(r['service_date'].date()), 'late': int(r['late']), 'project1_probability': float(prob)})
print(rows.dtypes)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(json.dumps(out[0], indent=1))
